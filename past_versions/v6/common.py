"""The robot program's main loop, shared by the striker and the goalie.
Robot = all the sensor / motor threads of one robot. Brain.tick() runs 100 times a second:
sensors -> World (world.py) -> strategy -> wheel speeds (motion.py) -> motors. run_robot() starts it all."""
import json
import math
import os
import threading
import time
import traceback

import keep_away
import robot_config as cfg
from motion import Mover
from world import Pose, World, goal_colour_from_view, heading_from_goals, heading_from_lines, own_goal_ahead
from utils import other_goal, rotate, wrap_pi

# TUNE
CAMERA_BLIND = 0.3
VISION_STALL = 1.5
COMMS_STALL = 1.0
READY_TIMEOUT = 10.0
WATCHDOG_PERIOD = 1.0
STATUS_PERIOD = 1.0
STATE_FILE = "/dev/shm/germinc_state.json"   # RAM disk: survives a program restart, cleared on reboot
STATE_MAX_AGE = 30.0
CAM_HEADING_WRONG = math.radians(100)
POSE_AHEAD_MAX = 0.3     # TUNE: s, longest camera delay the pose is moved forward over; 0 = off
POSE_AHEAD_CM = 10.0     # TUNE: most cm the pose is moved forward
CAM_VOTES_PAUSED = 20
HEADING_VOTES = 8           # camera pictures in a row that must agree on the heading seen
HEADING_AGREE = math.radians(10)
PUT_DOWN_SQUARE = math.radians(25)   # the heading seen is only used when it is further than this from the expected one
TURNED_AWAY = math.radians(60)       # gyro heading beyond this + own goal ahead = put down facing our own goal
CAM_VOTES_RUNNING = 50
LED_STEP = 50
LED_MAX = 65535
LED_HEADROOM = 3000


class Robot:
    goal_switch = None
    zeroed_for = None
    _pause_shift = 0.0
    _free_zero = False
    _cam_votes = 0
    _cam_heading = 0.0
    _headings_seen = ()
    _heading_frame_t = None
    _facing_own_goal = False

    def __init__(self, hw):
        from comms import TeammateLinkThread      # Pi-only imports, so the simulator can use this class
        from hardware import IMUThread, PCBThread, make_kicker, make_motors
        from vision import VisionThread
        from world import LocalisationThread

        self.imu = IMUThread()
        self.imu.start()
        self.motors = make_motors(hw)
        self.motors.start()
        self.kicker = make_kicker(hw)
        self.pcb = PCBThread()
        self.pcb.start()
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
        print("Waiting for sensors...")
        give_up_at = time.monotonic() + timeout
        while not (self.imu.ready and self.vision.ready and self.pcb.ready):
            if time.monotonic() > give_up_at:
                print(f"Sensors not all ready after {timeout:.0f} s (imu {self.imu.ready}, camera {self.vision.ready}, "
                      f"pcb {self.pcb.ready}) - running anyway")
                return
            time.sleep(0.05)

    def check_threads(self):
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
        state = {"t": time.time(), "compass": self.imu.compass(), "attack": self.attack,
                 "brightness": self.leds.brightness}
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, STATE_FILE)

    def load_state(self):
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
        self.motors.set(speeds)
        self.motors.set_dribbler(dribbler_on)
        if kick and self.kicker is not None:
            self.kicker.kick()

    def attack_goal(self, det):
        if self.goal_switch is None or cfg.GOAL_FROM_CAMERA:
            return goal_colour_from_view(det, self.attack)
        return goal_colour_from_switch(self.goal_switch.is_active)

    def standby(self, colours, det):
        self.motors.stop()
        self.attack = self.attack_goal(det)
        self.leds.step(colours)
        self.zero_heading(det)
        self.pcb.retry_ir()

    def zero_heading(self, det=None):
        """While paused: where is the robot facing? The rules put it down facing the attack goal (kick-off) or, after a
        penalty, in our own corner facing our own goal, about 105 deg round. In order of trust: the lines and goals the
        camera sees, the gyro if it says we were turned away and our own goal is ahead, else straight at the attack goal."""
        heading_before_pause = wrap_pi(self.imu.compass() + self._pause_shift)
        if self.zeroed_for != self.attack:
            self._free_zero = True
            self.zeroed_for = self.attack
        put_down_facing_goal = abs(heading_before_pause) < cfg.ZERO_MAX_ERR
        if self._free_zero or abs(heading_before_pause) < TURNED_AWAY:
            self._facing_own_goal = False
        elif own_goal_ahead(det, self.attack):
            self._facing_own_goal = True
        compass = self.imu.compass()
        if self._facing_own_goal:
            expected = heading_before_pause
        elif self._free_zero or not cfg.REF_MODULE or put_down_facing_goal:
            expected = 0.0
        else:
            expected = compass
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
        seen = self._camera_says_turned(det, wrap_pi(self.imu.compass() + dh), CAM_VOTES_RUNNING, both_only=True)
        if seen is None:
            return False
        self.imu.zero(wrap_pi(seen - dh))
        self._cam_votes = 0
        self.loc.relocalise()
        return True

    def _camera_says_turned(self, det, compass, votes_needed, both_only=False):
        seen = heading_from_goals(det, self.attack, both_only)
        if seen is not None:
            if abs(wrap_pi(seen - compass)) > CAM_HEADING_WRONG:
                self._cam_votes += 1
                self._cam_heading = seen
            else:
                self._cam_votes = 0
        return self._cam_heading if self._cam_votes >= votes_needed else None

    def on_pause(self):
        self.world.reset()
        self.mover.reset()
        self.loc.relocalise()
        self._pause_shift = 0.0
        self._free_zero = False
        self._cam_votes = 0
        self._headings_seen = ()
        self._facing_own_goal = False

    def shutdown(self):
        print("Shutting down safely...")

        def attempt(what, fn):
            try:
                fn()
            except Exception as e:
                print(f"shutdown: {what} failed: {e!r}")

        attempt("stop motors", self.motors.stop)
        if self.kicker is not None:
            attempt("kicker", self.kicker.close)
        for driver in self.motors.drivers:
            attempt("clear faults", driver.clear_faults)
        time.sleep(0.05)      # lets the motor thread send the stop

        for thread in (self.loc, self.motors, self.imu, self.pcb):
            thread.running = False
        attempt("stop camera", self.vision.stop)
        attempt("stop comms", self.comms.stop)
        for thread in (self.vision, self.loc, self.motors, self.imu, self.pcb, self.comms):
            attempt("join", lambda: thread.join(timeout=1.0))
        attempt("close camera", self.vision.close)
        print("Robot stopped.")


class CameraWatch:
    def __init__(self):
        self.frame_id = None
        self.t = time.monotonic()

    def blind(self, frame_id):
        now = time.monotonic()
        if frame_id != self.frame_id:
            self.frame_id, self.t = frame_id, now
        return now - self.t > CAMERA_BLIND


def pose_now(pose, vel, odometry=None):
    """The pose moved on over the time since its camera picture was taken: by the distance the wheel encoders
    measured (odometry), or else by the robot's velocity (vel, cm/s)."""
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


class Brain:
    idle_state = {"bot active": 0}

    def __init__(self, bot, strategy, log=print):
        self.bot = bot
        self.log = log
        self.strategy = strategy
        self.robot_active = None
        self.status = ""
        self.camera = CameraWatch()

    def tick(self, paused):
        bot = self.bot
        strategy = self.strategy
        colours = bot.pcb.snapshot()
        frame_id, det = bot.vision.frame_id, bot.vision.latest()
        blind = self.camera.blind(frame_id)

        if paused:
            if self.robot_active or self.robot_active is None:
                self.log("Paused")
                self.robot_active = False
                strategy.reset()
                bot.on_pause()
            bot.comms.my_state.update(self.idle_state)
            bot.standby(colours, det)
            return
        if not self.robot_active:
            self.log(f"running, attacking {bot.attack}")
            self.robot_active = True
        if blind:
            bot.actuate((0, 0, 0, 0), getattr(self, "dribbler_on", False), False)
            bot.comms.my_state.update(self.idle_state)
            self.status = "camera blind - standing still"
            return

        pose = bot.loc.get()
        if bot.check_heading(det, pose.dh):
            self.log("heading turned round from the goals")
            pose = bot.loc.get()
        compass = wrap_pi(bot.imu.compass() + pose.dh)
        mate = bot.comms.teammate()
        world = bot.world
        ir = bot.pcb.ir_snapshot() if hasattr(bot.pcb, "ir_snapshot") else None
        world.update(frame_id, det, pose, bot.attack, mate, ir, colours, compass, bot.mover.vel)
        # ball and obstacles above are placed with the pose of their picture; where to drive from uses the pose now
        pose = world.pose = pose_now(pose, getattr(getattr(bot.loc, "loc", None), "vel", None),
                                     getattr(bot.loc, "odometry", None))
        line = world.line

        desired_pos, desired_heading, dribbler_on = strategy.update(world, compass, mate, line.touches)
        speeds = bot.mover.step(desired_pos, desired_heading, compass, line, pose, **strategy.speed,
                                dribbler_on=dribbler_on)
        kick = strategy.kick and not own_goal_ahead(det, bot.attack)
        bot.actuate(speeds, dribbler_on, kick)
        if hasattr(strategy, "note_kick"):
            strategy.note_kick()

        bot.comms.my_state.update({
            "bot active": 1,
            **self.extra_state(),
            "chasing": strategy.chasing,
            "has ball": world.ball_in_capture,
            "pos": [round(pose.x), round(pose.y)] if pose.confident else None,
            "ball": [round(v) for v in world.ball_own_field] if world.ball_own_field else None,
            "ball seen": world.ball_own_field is not None and world.ball_hidden is None,   # by our camera, not guessed
            "opps": [[round(v) for v in o] for o in world.opponents_own],
        })

        self.desired_pos, self.line, self.dribbler_on = desired_pos, line, dribbler_on
        line_text = "ON " + line.source if line.on_line else "off"
        self.status = (f"botstate={strategy.botstate} {strategy.phase} ball:{strategy.possession or '-'} line={line_text} "
                       f"pos=({pose.x:.0f},{pose.y:.0f})+-{pose.std:.0f} ball={world.ball}({world.ball_source}) "
                       f"goals={world.goal_source} cam delay={1000 * (time.monotonic() - pose.t):.0f}ms"
                       f"{odometry_text(getattr(bot.loc, 'odometry', None))}")

    def extra_state(self):
        return {}


def odometry_text(odometry):
    if odometry is None:
        return ""
    return " wheels=" + ("STALLED" if odometry.stalled else "moving" if odometry.moving else "still")


class TickGuard:
    RESET_AFTER = 20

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
    from gpiozero import DigitalInputDevice
    if cfg.REF_MODULE:      # comms module OUT1: 3.3 V = play, pulled down so unplugged = stopped
        pin = DigitalInputDevice(cfg.SWITCH_PIN, pull_up=False)
        return lambda: not pin.is_active
    pin = DigitalInputDevice(cfg.SWITCH_PIN, pull_up=True)
    return lambda: pin.is_active


def run_robot(hw, brain_cls):
    from gpiozero import DigitalInputDevice

    is_paused = _pause_input()
    bot = Robot(hw)
    bot.goal_switch = DigitalInputDevice(cfg.GOAL_SWITCH_PIN, pull_up=True)
    mode_switch = None
    if cfg.KEEP_AWAY_SWITCH_PIN is not None:
        mode_switch = DigitalInputDevice(cfg.KEEP_AWAY_SWITCH_PIN, pull_up=True)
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
            if mode_switch is not None:
                keep_away.KEEP_AWAY = mode_switch.is_active   # flip the switch to keep the ball instead of attacking
            guard.tick(paused)
            bot.check_threads()
            if paused:
                time.sleep(0.02)
                next_loop = time.monotonic()
                continue
            if time.monotonic() >= next_status:
                print(guard.brain.status)      # once a second: 100 lines/s filled the systemd journal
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
    return cfg.GOAL_SWITCH_CLOSED if closed else other_goal(cfg.GOAL_SWITCH_CLOSED)


def keep_rate(next_loop):
    next_loop += cfg.CONTROL_PERIOD
    sleep_time = next_loop - time.monotonic()
    if sleep_time > 0:
        time.sleep(sleep_time)
        return next_loop
    return time.monotonic()
