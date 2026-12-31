"""The robot program's main loop, shared by the striker and the goalie.

  run_robot()     starts everything and then calls Brain.tick() 100 times a second (cfg.CONTROL_PERIOD)
  Brain.tick()    one loop: sensors -> World (world.py) -> strategy -> wheel speeds (motion.py) -> motors.
                  Start reading there
  Robot           all the parts of one robot that run at the same time in threads of their own: IMU, camera, colour
                  PCB, IR PCB, position, motors, Wi-Fi
  PushBack        pushes back at an opponent that pushes us
  TickGuard       keeps the robot going when tick() has an error
  LedCalibrator   sets the brightness of the LEDs under the robot while it is paused"""
import json
import math
import os
import threading
import time
import traceback

import field
import robot_config as cfg
from motion import Mover
from world import (Odometry, Pose, World, fit_velocity, goal_colour_from_view, heading_from_goals, heading_from_lines,
                   own_goal_ahead)
from utils import other_goal, rotate, wrap_pi

# TUNE
CAMERA_BLIND = 0.3              # s without a new picture: the robot stands still
VISION_STALL = 1.5              # s without a new picture: the camera is started again
COMMS_STALL = 1.0               # s without a loop of the Wi-Fi thread: it is started again
READY_TIMEOUT = 10.0            # s it waits for the sensors at the start
WATCHDOG_PERIOD = 1.0           # s between two checks of the threads
STATUS_PERIOD = 1.0             # s between two status lines
STATE_FILE = "/dev/shm/germinc_state.json"  # in memory: stays when the program is started again, gone after a reboot
STATE_MAX_AGE = 30.0            # s: an older state file is not used
CAM_HEADING_WRONG = math.radians(100)  # the goals show a heading this far from the compass: the compass is wrong
POSE_AHEAD_MAX = 0.3            # TUNE: s, longest camera delay the position is moved on by (0 = off)
POSE_AHEAD_CM = 10.0            # TUNE: most cm it is moved on
CAM_VOTES_PAUSED = 20           # pictures that must show it while paused ...
CAM_VOTES_RUNNING = 50          # ... and while playing
HEADING_VOTES = 8               # pictures in a row that must agree on the heading seen ...
HEADING_AGREE = math.radians(10)  # ... this closely
PUT_DOWN_SQUARE = math.radians(25)  # the heading seen is only used when it is further than this from the expected one
# IMU heading further round than this and our own goal ahead = put down facing our own goal
TURNED_AWAY = math.radians(60)
LED_STEP = 50                   # how much the LED brightness changes per loop
LED_MAX = 65535                 # highest LED brightness
LED_HEADROOM = 3000             # the highest LDR reading should be at most this much over cfg.LDR_LINE_THRESHOLD


class Robot:
    """One robot with all its parts. hw = cfg.AttackRobot or cfg.DefenseRobot."""

    goal_switch = None        # the goal switch, set by run_robot()
    zeroed_for = None         # the goal colour that the heading was set for last
    _pause_shift = 0.0        # how much the heading was changed since the pause began
    _free_zero = False        # True = the goal was switched: the heading starts again at 0
    _cam_votes = 0            # pictures so far in which the goals showed another heading ...
    _cam_heading = 0.0        # ... and that heading
    _headings_seen = ()       # the last headings from lines and goals ...
    _heading_frame_t = None   # ... and the time of the picture of the last one
    _facing_own_goal = False  # True = it was put down facing our own goal

    def __init__(self, hw):
        from comms import TeammateLinkThread      # Pi-only imports, so the simulator can use this class
        from hardware import ColourPCBThread, IMUThread, IRPCBThread, make_kicker, make_motors
        from vision import VisionThread
        from world import LocalisationThread

        self.imu = IMUThread()
        self.imu.start()
        self.motors = make_motors(hw)
        self.motors.start()
        self.pcb = ColourPCBThread()
        self.pcb.start()
        self.ir_pcb = IRPCBThread()
        self.ir_pcb.start()
        self.kicker = make_kicker(hw, self.ir_pcb)
        self.comms = TeammateLinkThread(hw.ROBOT_ID)
        self.comms.start()
        self.vision = VisionThread(self.imu.compass)
        self.vision.start()

        self.attack = "yellow"
        self.loc = LocalisationThread(self.vision, lambda: self.attack)
        if cfg.WHEEL_ODOMETRY:
            self.motors.compass = self.imu.compass
            self.loc.odometry = self.motors.odometry
        self.loc.start()

        self.world = World()
        self.mover = Mover()
        self.leds = LedCalibrator(self.pcb)

        self.hw = hw
        self._next_check = 0.0
        self._restarting = set()
        self.restarts = {"vision": 0, "comms": 0}
        self.load_state()

    def wait_ready(self, timeout=READY_TIMEOUT):
        """Waits until IMU, camera and colour PCB give values, at most timeout seconds."""
        print("Waiting for sensors...")
        give_up_at = time.monotonic() + timeout
        while not (self.imu.ready and self.vision.ready and self.pcb.ready):
            if time.monotonic() > give_up_at:
                print(f"Sensors not all ready after {timeout:.0f} s (imu {self.imu.ready}, camera {self.vision.ready}, "
                      f"colour PCB {self.pcb.ready}) - running anyway")
                return
            time.sleep(0.05)

    def check_threads(self):
        """Once every WATCHDOG_PERIOD: starts the camera or the Wi-Fi again when it has stopped, and saves the state."""
        now = time.monotonic()
        if now < self._next_check:
            return
        self._next_check = now + WATCHDOG_PERIOD
        try:
            vision, comms = self.vision, self.comms
            if not vision.is_alive() or now - vision.last_frame_t > VISION_STALL:
                self._restart("vision", self._new_vision)
            if not comms.is_alive() or now - comms.last_loop_t > COMMS_STALL:
                self._restart("comms", self._new_comms)
            self.save_state()
        except Exception:
            print("check_threads failed:")
            traceback.print_exc()

    def _restart(self, name, make):
        """Calls make() in the background. name = what is started again."""
        if name in self._restarting:
            return
        self._restarting.add(name)
        self.restarts[name] += 1
        print(f"[watchdog] {name} thread dead or stuck - restarting ({self.restarts[name]})")

        def restart_in_background():
            try:
                make()
                print(f"[watchdog] {name} restarted")
            except Exception:
                print(f"[watchdog] {name} restart failed (trying again in a second):")
                traceback.print_exc()
            finally:
                self._restarting.discard(name)
        threading.Thread(target=restart_in_background, daemon=True).start()

    def _new_vision(self):
        from vision import VisionThread
        old = self.vision
        old.stop()
        old.join(timeout=1.0)
        old.close()
        new = VisionThread(self.imu.compass, first_frame_id=old.frame_id + 1)
        new.start()
        self.vision = new
        self.loc.vision = new

    def _new_comms(self):
        from comms import TeammateLinkThread
        old = self.comms
        old.stop()
        old.join(timeout=1.0)
        new = TeammateLinkThread(self.hw.ROBOT_ID)
        new.my_state = old.my_state
        new.enabled = old.enabled
        new.start()
        self.comms = new

    def save_state(self):
        """Writes heading, goal and LED brightness to a file, so that a program that is started again can go on."""
        state = {"t": time.time(), "compass": self.imu.compass(), "attack": self.attack,
                 "brightness": self.leds.brightness}
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, STATE_FILE)

    def load_state(self):
        """Reads that file, when it is not older than STATE_MAX_AGE."""
        try:
            with open(STATE_FILE) as f:
                state = json.load(f)
            age = time.time() - state["t"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        if not 0 <= age < STATE_MAX_AGE:
            return
        print(f"Restarted {age:.0f} s after the last run: carrying on heading {state['compass']:.2f} rad, "
              f"attacking {state['attack']}")
        self.imu.continue_from(state["compass"])
        self.attack = state["attack"]
        self.zeroed_for = self.attack
        self.leds.brightness = state["brightness"]
        self.pcb.set_brightness(self.leds.brightness)

    def actuate(self, speeds, dribbler_on, kick):
        """Sends the wheel speeds, the dribbler and the kick to the electronics."""
        self.motors.set(speeds)
        self.motors.set_dribbler(dribbler_on)
        if kick and self.kicker is not None:
            self.kicker.kick()

    def attack_goal(self, det):
        """The colour of the goal we attack, from the switch or from the camera."""
        if self.goal_switch is None or cfg.GOAL_FROM_CAMERA:
            return goal_colour_from_view(det, self.attack)
        return goal_colour_from_switch(self.goal_switch.is_active)

    def standby(self, colours, det):
        """What the robot does all the time while it is paused."""
        self.motors.stop()
        self.attack = self.attack_goal(det)
        self.leds.step(colours)
        self.zero_heading(det)

    def zero_heading(self, det=None):
        """While paused: which way does the robot face? The rules put it down facing the goal we attack, or after a
        penalty in our own corner facing our own goal. In this order: what the camera sees (lines and goals), the
        IMU when it says that we were turned far round and our own goal is ahead, else straight at the goal we
        attack."""
        heading_before_pause = wrap_pi(self.imu.compass() + self._pause_shift)
        if self.zeroed_for != self.attack:
            self._free_zero = True
            self.zeroed_for = self.attack
        # were we put down facing our own goal? Turned far round, and our own goal is ahead
        put_down_facing_goal = abs(heading_before_pause) < cfg.ZERO_MAX_ERR
        if self._free_zero or abs(heading_before_pause) < TURNED_AWAY:
            self._facing_own_goal = False
        elif own_goal_ahead(det, self.attack):
            self._facing_own_goal = True
        # the heading we expect, without the camera's lines
        compass = self.imu.compass()
        if self._facing_own_goal:
            expected = heading_before_pause
        elif self._free_zero or not cfg.REF_MODULE or put_down_facing_goal:
            expected = 0.0
        else:
            expected = compass
        # the camera wins when it clearly sees another heading
        seen = self._heading_seen(det)
        if seen is None:
            seen = self._camera_says_turned(det, expected, CAM_VOTES_PAUSED)
        elif abs(wrap_pi(seen - expected)) < PUT_DOWN_SQUARE:
            seen = None
        facing = expected if seen is None else seen
        if facing != compass:
            self.imu.zero(facing)
            self._pause_shift = wrap_pi(heading_before_pause - facing)

    def _heading_seen(self, det):
        """The heading from lines and goals, when HEADING_VOTES pictures in a row agree. None = not sure."""
        if det is not None and det.t != self._heading_frame_t:
            self._heading_frame_t = det.t
            seen = heading_from_lines(det, self.attack)
            if seen is None:
                seen = heading_from_goals(det, self.attack, both_only=True)
            self._headings_seen = [] if seen is None else [*self._headings_seen, seen][-HEADING_VOTES:]
        votes = self._headings_seen
        if len(votes) < HEADING_VOTES or max(abs(wrap_pi(v - votes[-1])) for v in votes) > HEADING_AGREE:
            return None
        return wrap_pi(votes[-1] + sum(wrap_pi(v - votes[-1]) for v in votes) / len(votes))

    def check_heading(self, det, dh=0.0):
        """While playing: when both goals show many times that the heading is far wrong, it is corrected. True = just
        done. dh = correction from the localisation."""
        seen = self._camera_says_turned(det, wrap_pi(self.imu.compass() + dh), CAM_VOTES_RUNNING, both_only=True)
        if seen is None:
            return False
        self.imu.zero(wrap_pi(seen - dh))
        self._cam_votes = 0
        self.loc.relocalise()
        return True

    def _camera_says_turned(self, det, compass, votes_needed, both_only=False):
        """The heading the goals show, when it was further than CAM_HEADING_WRONG from the compass in votes_needed
        pictures. Else None."""
        seen = heading_from_goals(det, self.attack, both_only)
        if seen is not None:
            if abs(wrap_pi(seen - compass)) > CAM_HEADING_WRONG:
                self._cam_votes += 1
                self._cam_heading = seen
            else:
                self._cam_votes = 0
        return self._cam_heading if self._cam_votes >= votes_needed else None

    def on_pause(self):
        """Forgets everything about the game that was just stopped."""
        self.world.reset()
        self.mover.reset()
        self.loc.relocalise()
        self._pause_shift = 0.0
        self._free_zero = False
        self._cam_votes = 0
        self._headings_seen = ()
        self._facing_own_goal = False

    def shutdown(self):
        """Stops the motors and all threads. An error in one step does not stop the next steps."""
        print("Shutting down safely...")

        def attempt(what, fn):
            try:
                fn()
            except Exception as e:
                print(f"shutdown: {what} failed: {e!r}")

        attempt("stop motors", self.motors.stop)
        for driver in self.motors.drivers:
            attempt("clear faults", driver.clear_faults)
        time.sleep(0.05)      # lets the motor thread send the stop

        for thread in (self.loc, self.motors, self.imu, self.pcb, self.ir_pcb):
            thread.running = False
        attempt("stop camera", self.vision.stop)
        attempt("stop comms", self.comms.stop)
        for thread in (self.vision, self.loc, self.motors, self.imu, self.pcb, self.ir_pcb, self.comms):
            attempt("join", lambda: thread.join(timeout=1.0))
        attempt("close camera", self.vision.close)
        print("Robot stopped.")


class CameraWatch:
    """Notices when no new camera picture has come for CAMERA_BLIND seconds."""

    def __init__(self):
        self.frame_id = None
        self.t = time.monotonic()

    def blind(self, frame_id):
        now = time.monotonic()
        if frame_id != self.frame_id:
            self.frame_id, self.t = frame_id, now
        return now - self.t > CAMERA_BLIND


def pose_now(pose, vel, odometry=None):
    """The position moved on by what we drove since the camera picture was taken: as far as the wheel encoders say
    (odometry), or by our speed (vel, cm/s)."""
    if not pose.confident:
        return pose
    now = time.monotonic()
    if now - pose.t <= POSE_AHEAD_MAX and odometry is not None:
        d = odometry.delta(pose.t, now)
        if d is not None:
            dx, dy = rotate(d, pose.dh)
            return Pose(pose.x + dx, pose.y + dy, pose.std, pose.t, pose.dh)
    if vel is None:
        return pose
    dt = min(max(now - pose.t, 0.0), POSE_AHEAD_MAX)
    dx, dy = vel[0] * dt, vel[1] * dt
    shift = math.hypot(dx, dy)
    if shift > POSE_AHEAD_CM:
        dx, dy = dx * POSE_AHEAD_CM / shift, dy * POSE_AHEAD_CM / shift
    return Pose(pose.x + dx, pose.y + dy, pose.std, pose.t, pose.dh)


# ======== Pushing back at an opponent that pushes us
# We are pushed when an opponent is right next to us and we move away from it faster than our wheels were told to.
# Brain.tick() calls sense() every loop to notice that, and drive() to change the strategy's target while it lasts.

PUSH_BACK = True         # False = never push back
MOTOR_LAG = 0.08         # TUNE: s the robot takes to follow a new wheel speed
PUSH_WINDOW = 0.12       # s of positions the slide speed is worked out from
PUSH_MIN_SPAN = 0.09     # s of positions needed before it is trusted
SLIDE_SPEED = 30.0       # TUNE: cm/s we move away from the opponent faster than the wheels were told to
BACK_SPEED = 8.0         # cm/s we really move away from it (less = we are only blocked, not pushed)
SLIDE_MAX = 300.0        # cm/s: a faster slide is a mistake in the position
# cm between the robots' centres: closer than this it touches us, or the ball is in between
PUSH_TOUCH = 2 * cfg.ROBOT_RADIUS + 2 * cfg.BALL_RADIUS + 3.0
PUSH_LET_GO = 0.1        # s without any slide before the push back ends
PUSH_OVER = 3.0          # cm we push it back past the place where the push started
AWAY_WANTED = 10.0       # cm: the strategy wants to go further away from the opponent than this: let it
PUSH_HOME = -0.3         # "towards our own goal" = the y of the push direction is below this
PUSH_POWER = 1.5         # speed of the push back in BASE_SPEEDs


class PushBack:
    """Notices that we are pushed (sense) and pushes back (drive). home_only = True: only when pushed towards our own
    goal."""

    def __init__(self, home_only=False):
        """home_only = True: only drives back when pushed towards our own goal."""
        self.home_only = home_only
        self.reset()

    def reset(self):
        self.driven = Odometry()      # where the wheel commands alone would have taken us
        self.wheels = [0.0] * 4
        self.track = []
        self.opponent = None
        self.start = None
        self.last_slide = -1e9
        self.slide = (0.0, 0.0)

    def sense(self, pose, compass, commanded, opponents):
        """Called every loop. commanded = the wheel speeds sent in the last loop. Sets self.opponent to the arrow from
        the opponent to us while it pushes us, else to None."""
        # where the wheels alone would have taken us
        now = time.monotonic()
        a = min(cfg.CONTROL_PERIOD / MOTOR_LAG, 1.0)
        self.wheels = [w + (c - w) * a for w, c in zip(self.wheels, commanded)]
        self.driven.add(now, self.wheels, commanded, compass)
        if not pose.confident:
            self.track, self.opponent = [], None
            return
        if self.track and pose.t <= self.track[-1][0]:
            return
        told = self.driven.at(pose.t)
        if told is None:
            return
        # the last PUSH_WINDOW seconds: how far we moved more than the wheels did, and where we were
        self.track.append((pose.t, pose.x - told[0], pose.y - told[1], pose.x, pose.y))
        while pose.t - self.track[0][0] > PUSH_WINDOW:
            self.track.pop(0)
        if pose.t - self.track[0][0] < PUSH_MIN_SPAN:
            return
        self.slide = fit_velocity([p[:3] for p in self.track])
        real = fit_velocity([(p[0], p[3], p[4]) for p in self.track])
        # is there an opponent right next to us, and do we slide away from it?
        near = min(opponents, key=lambda o: math.dist(o, (pose.x, pose.y)), default=None)
        if near is None or not 1.0 < math.dist(near, (pose.x, pose.y)) < PUSH_TOUCH or in_their_box(near):
            self.opponent = None
            return
        d = math.dist(near, (pose.x, pose.y))
        n = ((pose.x - near[0]) / d, (pose.y - near[1]) / d)
        slide = self.slide[0] * n[0] + self.slide[1] * n[1]
        away = real[0] * n[0] + real[1] * n[1]
        if SLIDE_SPEED < slide < SLIDE_MAX and (away > BACK_SPEED or self.opponent is not None):
            if self.opponent is None:
                self.start = (self.track[0][3], self.track[0][4])
            self.last_slide = now
            self.opponent = n
        elif self.opponent is not None:
            self.opponent = n if now - self.last_slide < PUSH_LET_GO else None

    def drive(self, desired_pos, speed, pose, holding=False):
        """The strategy's target and speed, changed while an opponent pushes us. When the strategy wants to drive
        against it anyway: at full power. Else: straight back at it (keeping a part of the way sideways), until we
        are where the push started. holding = we have the ball in the dribbler: nothing is changed."""
        if not PUSH_BACK or self.opponent is None or holding:
            return desired_pos, speed
        n = self.opponent
        full = {**speed, "base_speed": PUSH_POWER * cfg.BASE_SPEED, "spd_multi": 1.0, "smooth": 0.5}
        # how far the strategy wants to go away from the opponent, and how far we were pushed (cm)
        out = desired_pos[0] * n[0] + desired_pos[1] * n[1]
        lost = (pose.x - self.start[0]) * n[0] + (pose.y - self.start[1]) * n[1]
        if out < -PUSH_OVER:
            return desired_pos, full
        if lost < -PUSH_OVER or out > AWAY_WANTED or (self.home_only and n[1] > PUSH_HOME):
            return desired_pos, speed
        side = [desired_pos[0] - out * n[0], desired_pos[1] - out * n[1]]
        length = math.hypot(*side)
        if length > 10.0:
            side = [s * 10.0 / length for s in side]
        return [side[0] - n[0] * 20.0, side[1] - n[1] * 20.0], full


def in_their_box(p):
    """True when a robot at p is in their penalty area, or partly in it."""
    r = cfg.ROBOT_RADIUS
    return abs(p[0]) < field.PENALTY_W / 2 + r and p[1] > field.ATTACK_GOAL_Y - field.PENALTY_D - r


# ======== The loop

class Brain:
    """One robot's loop. bot = Robot, strategy = GoalieStrategy or StrikerStrategy from strategy.py (or strategy_int.py,
    strategy_nodribbler.py)."""

    idle_state = {"bot active": 0}  # what the teammate is told while we are paused
    push_home_only = False  # True = pushes back only when it is pushed towards our own goal

    def __init__(self, bot, strategy, log=print):
        self.bot = bot
        self.log = log
        self.strategy = strategy
        self.robot_active = None
        self.status = ""
        self.camera = CameraWatch()
        self.push = PushBack(self.push_home_only)

    def tick(self, paused):
        """One loop: the strategy looks at the world and the teammate's message and gives an Action (direction,
        distance, speed, facing, dribbler, kick, message: see strategy.py). This makes the robot do it."""
        bot = self.bot
        colours = bot.pcb.snapshot()
        frame_id, det = bot.vision.frame_id, bot.vision.latest()
        blind = self.camera.blind(frame_id)

        if paused:
            self.pause(colours, det)
            return
        if not self.robot_active:
            self.log(f"running, attacking {bot.attack}")
            self.robot_active = True
        if blind:
            bot.actuate((0, 0, 0, 0), getattr(self, "dribbler_on", False), False)
            bot.comms.my_state.update(self.idle_state)
            self.status = "camera blind - standing still"
            return

        # 1. where are we, and which way do we face?
        pose = bot.loc.get()
        if bot.check_heading(det, pose.dh):
            self.log("heading turned round from the goals")
            pose = bot.loc.get()
        compass = wrap_pi(bot.imu.compass() + pose.dh)

        # 2. what is going on? world.update() uses the position where the camera picture was taken
        mate = bot.comms.teammate()
        world = bot.world
        ir = bot.ir_pcb.snapshot() if cfg.IR_ON_PCB else None
        world.update(frame_id, det, pose, bot.attack, mate, ir, colours, compass, bot.mover.vel)
        self.push.sense(pose, compass, bot.mover.last_speeds, world.opponents)
        # from here on: the position now
        pose = world.pose = pose_now(pose, getattr(getattr(bot.loc, "loc", None), "vel", None),
                                     getattr(bot.loc, "odometry", None))

        # 3. what do we do? The strategy says which way to drive, how far, how fast and which way to face
        action, line = self.strategy.update(world, mate), world.line
        target = [-math.sin(action.direction) * action.distance, math.cos(action.direction) * action.distance]
        settings = dict(action.settings)
        if action.speed is not None:
            settings["spd_multi"] = action.speed
        target, settings = self.push.drive(target, settings, pose, action.dribbler and world.ball_in_capture)

        # 4. do it
        wheels = bot.mover.step(target, action.facing, compass, line, pose, **settings, dribbler_on=action.dribbler)
        kick = action.kick and not own_goal_ahead(det, bot.attack)
        bot.actuate(wheels, action.dribbler, kick)

        # 5. tell the teammate and the screen
        self.action, self.desired_pos, self.desired_heading = action, target, action.facing
        self.line, self.dribbler_on = line, action.dribbler
        bot.comms.my_state.update(self.message(world, pose))
        self.status = self.status_text(world, pose)

    def pause(self, colours, det):
        """The robot is switched to pause: stand still and get ready for the next start."""
        bot = self.bot
        if self.robot_active or self.robot_active is None:
            self.log("Paused")
            self.robot_active = False
            self.strategy.reset()
            self.push.reset()
            bot.on_pause()
        bot.comms.my_state.update(self.idle_state)
        bot.standby(colours, det)

    def message(self, world, pose):
        """What the teammate is told: the strategy's message, and what we see. All places are on the field, in whole
        cm."""
        ball = world.ball_own_field
        return {
            "bot active": 1,
            **self.action.message,
            "has ball": world.ball_in_capture,
            "pos": [round(pose.x), round(pose.y)] if pose.confident else None,
            "ball": [round(v) for v in ball] if ball else None,
            "ball seen": ball is not None and world.ball_hidden is None,        # our camera sees it: not a guess
            "opps": [[round(v) for v in place] for place in world.opponents_own],
        }

    def status_text(self, world, pose):
        """The line that is printed once a second."""
        bot, strategy, line = self.bot, self.strategy, world.line
        line_text = "ON " + line.source if line.on_line else "off"
        return (f"state={strategy.state} ball:{strategy.possession or '-'} line={line_text} "
                f"pos=({pose.x:.0f},{pose.y:.0f})+-{pose.std:.0f} ball={world.ball}({world.ball_source}) "
                f"goals={world.goal_source} cam delay={1000 * (time.monotonic() - pose.t):.0f}ms"
                f"{odometry_text(getattr(bot.loc, 'odometry', None))}{' PUSHED' if self.push.opponent else ''}")


def odometry_text(odometry):
    """What the wheels do, for the status line."""
    if odometry is None:
        return ""
    return " wheels=" + ("STALLED" if odometry.stalled else "moving" if odometry.moving else "still")


class TickGuard:
    """Calls tick(). When it has an error: stops the motors, prints the error and goes on with the next loop."""

    RESET_AFTER = 20        # errors in a row before everything is reset

    def __init__(self, brain, log=print):
        self.brain = brain
        self.log = log
        self.errors = 0
        self.in_row = 0

    def tick(self, paused):
        try:
            self.brain.tick(paused)
        except Exception as e:
            self._crashed(e)
            return False
        if self.in_row:
            self.log(f"tick() working again after {self.in_row} bad loop(s)")
            self.in_row = 0
        return True

    def _crashed(self, e):
        """After RESET_AFTER errors in a row it also resets the strategy, the world and the mover."""
        self.errors += 1
        self.in_row += 1
        bot = self.brain.bot
        try:
            bot.motors.stop()
        except Exception:
            pass
        if self.in_row == 1:
            self.log(f"tick() crashed ({self.errors} so far), carrying on: {e!r}\n{traceback.format_exc()}")
        if self.in_row == self.RESET_AFTER:
            self.log(f"tick() crashed {self.in_row} loops in a row - resetting strategy, world and mover")
            for reset in (self.brain.strategy.reset, bot.world.reset, bot.mover.reset):
                try:
                    reset()
                except Exception:
                    pass


def _pause_input():
    """Gives a function that says if the robot is paused: from the switch, or from the referee's comms module."""
    from gpiozero import DigitalInputDevice
    if cfg.REF_MODULE:      # comms module OUT1: 3.3 V = play, pulled down so unplugged = stopped
        pin = DigitalInputDevice(cfg.SWITCH_PIN, pull_up=False)
        return lambda: not pin.is_active
    pin = DigitalInputDevice(cfg.SWITCH_PIN, pull_up=True)
    return lambda: pin.is_active


def run_robot(hw, brain_cls):
    """The whole program of one robot. hw = its settings, brain_cls = StrikerBrain or GoalieBrain."""
    from gpiozero import DigitalInputDevice

    is_paused = _pause_input()
    bot = Robot(hw)
    bot.goal_switch = DigitalInputDevice(cfg.GOAL_SWITCH_PIN, pull_up=True)
    if not cfg.GOAL_FROM_CAMERA:
        bot.attack = bot.attack_goal(None)
        print(f"Goal switch: attacking {bot.attack}")
    guard = TickGuard(brain_cls(bot))
    bot.wait_ready()

    print("Waiting for signal")
    failed = False
    try:
        next_loop = next_status = time.monotonic()
        while True:
            paused = is_paused()
            guard.tick(paused)
            bot.check_threads()
            if paused:
                time.sleep(0.02)
                next_loop = time.monotonic()
                continue
            if time.monotonic() >= next_status:
                print(guard.brain.status)
                next_status = time.monotonic() + STATUS_PERIOD
            next_loop = keep_rate(next_loop)
    except KeyboardInterrupt:
        print("User stopped.")
    except Exception as e:
        print(f"Unexpected error: {e!r}")
        traceback.print_exc()
        failed = True
    finally:
        bot.shutdown()
    if failed:
        raise SystemExit(1)


class LedCalibrator:
    """While paused the robot stands on the carpet: makes the LEDs brighter when the highest LDR reading is far over
    the line threshold, and darker when it is below it. (White gives low readings.)"""

    def __init__(self, pcb):
        self.pcb = pcb
        self.brightness = cfg.LED_BRIGHTNESS_START
        pcb.set_brightness(self.brightness)

    def step(self, colours):
        if not getattr(self.pcb, "ready", True):
            return
        brightest = max(colours)
        if brightest - LED_HEADROOM > cfg.LDR_LINE_THRESHOLD:
            self.brightness += LED_STEP
        elif brightest < cfg.LDR_LINE_THRESHOLD:
            self.brightness -= LED_STEP
        self.brightness = max(min(self.brightness, LED_MAX), 0)
        self.pcb.set_brightness(self.brightness)


def goal_colour_from_switch(closed):
    """The goal we attack, from the goal switch."""
    return cfg.GOAL_SWITCH_CLOSED if closed else other_goal(cfg.GOAL_SWITCH_CLOSED)


def keep_rate(next_loop):
    """Waits until the next loop should start. Gives the time of that loop."""
    next_loop += cfg.CONTROL_PERIOD
    sleep_time = next_loop - time.monotonic()
    if sleep_time > 0:
        time.sleep(sleep_time)
        return next_loop
    return time.monotonic()
