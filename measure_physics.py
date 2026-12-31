"""Measures the real robot's physics, for the numbers simulator.py guesses. Run on the Pi with the robot program
stopped (sudo systemctl stop germinc), on a real field, with the camera tuned (test_camera.py):

    python3 measure_physics.py camera    camera frame rate and delay                 robot anywhere, a goal in view
    python3 measure_physics.py turn      turn speed, speed-up / slow-down time        robot anywhere, room to spin
    python3 measure_physics.py drive     top speed, speed-up / slow-down time,        robot in front of one goal,
                                         wheel encoder scale                          facing the other goal
    python3 measure_physics.py dribble   fastest spin and sideways / backwards speed  ball in the dribbler, room
                                         the dribbler keeps the ball at               around the robot
    python3 measure_physics.py catch     fastest rolling ball the dribbler catches    you roll the ball at the robot
    python3 measure_physics.py ball      how fast the ball slows down, wall bounce    robot ~50 cm from a wall
    python3 measure_physics.py kick      ball speed for each kick pulse length        ball in the dribbler, room ahead
    python3 measure_physics.py all       all of the above, in this order
    python3 measure_physics.py report    the measured values as lines to paste into simulator.py / robot_config.py

    --goalie            use the DefenseRobot's motors (default AttackRobot)
    --pulses 0.02,0.04  kick pulse lengths in seconds for the kick test (at most MAX_KICK_PULSE)
    --fake              no robot: a made-up robot with known physics (fake_robot.py), to try the script on a PC

Each test saves its results into physics_results.json next to this file, and report reads it. Run camera first:
later tests use its delay, and dribble / kick use the drive and ball results when they exist.
Ctrl+C stops the motors and quits.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from collections import namedtuple

import numpy as np

import robot_config as cfg
from motion import field_to_robot, wheel_speeds
from utils import rotate, wrap_pi

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(HERE, "physics_results.json")
B = cfg.BASE_SPEED
R = cfg.ROBOT_RADIUS

# simulator.py's current values, used until a test has measured them
SIM_DEFAULTS = {"TOP_SPEED": 200.0, "TOP_SPIN": 6.0, "MOTOR_TAU": 0.08, "ENC_SLIP": 0.3, "BALL_FRICTION": 0.8,
                "BALL_BOUNCE": 0.5, "KICK_SPEED": 250.0, "DRIBBLE_MAX_SPIN": 6.0, "DRIBBLE_MAX_SIDE": 60.0,
                "DRIBBLE_CATCH_SPEED": 120.0, "CAMERA_EVERY": 3}
SIM_DT = 0.01                # simulator.py DT

LOOP = 0.01                  # seconds per control loop
MAX_KICK_PULSE = 0.1         # same cap as test_drive.py: longer pulses can overheat the solenoid

CAMERA_STILL_TIME = 3.0
CAMERA_SPIN = 0.5            # BASE_SPEEDs of turning for the delay measurement
CAMERA_SPIN_TIME = 3.0

TURN_LEVELS = (0.3, 0.6, 1.0, 1.5)   # BASE_SPEEDs of turning, 1.0 gives TOP_SPIN
TURN_TIME = 1.2
SETTLE = 0.8

DRIVE_LEVELS = (0.5, 1.0, 1.5)       # BASE_SPEEDs forward, 1.0 gives TOP_SPEED
DRIVE_STOP_GAP = 45.0        # cm from the goal the robot is told to stop at
DRIVE_MAX_TIME = 2.5
DRIVE_BACK_SPEED = 0.5
DRIVE_COAST = 1.0            # seconds recorded after the stop command

DRIBBLE_SIDE_LEVELS = (0.15, 0.25, 0.35, 0.5, 0.7, 1.0)   # BASE_SPEEDs sideways / backwards
DRIBBLE_SPIN_LEVELS = (0.15, 0.25, 0.35, 0.5, 0.7, 1.0)   # BASE_SPEEDs of turning
DRIBBLE_TRIAL_CM = 35.0
DRIBBLE_TRIAL_MAX_TIME = 2.0
DRIBBLE_WATCH = 1.5         # seconds after a trial the ball is watched for rolling away
DRIBBLE_BISECT = 2        # extra trials between the last kept and first lost level
LOST_DIST = R + 7.0          # ball seen further than this from the robot centre = not in the dribbler
LOST_FRAMES = 2

CATCH_ARRIVE = R + 5.0
CATCH_APPROACH = (R + 6.0, R + 45.0)
CATCH_WAIT = 1.0
CATCH_TIMEOUT = 6.0

BALL_RECORD_TIME = 8.0
BALL_TURN_DEG = 70.0         # direction change that counts as a bounce
BALL_MIN_SPEED = 15.0

KICK_PULSES = (0.02, 0.03, 0.04, 0.05)
KICK_REPEATS = 2
KICK_RECORD = 0.8
KICK_FIT_TIME = 0.4          # seconds after the kick used for its speed, before the ball reaches a wall

Frame = namedtuple("Frame", "t compass ball goals recv")
Row = namedtuple("Row", "t cmd compass odom_vel odom_xy")


# ============================== results file ==============================
def load_results():
    try:
        with open(RESULTS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_results(test, values):
    data = load_results()
    values["measured_at"] = time.strftime("%Y-%m-%d %H:%M")
    data[test] = values
    with open(RESULTS_FILE, "w") as f:
        json.dump(data, f, indent=1)
    print(f"Saved to {RESULTS_FILE}")


def known(name):
    """A sim value measured by an earlier test, else simulator.py's current value."""
    for values in load_results().values():
        if name in values.get("sim", {}):
            return values["sim"][name]
    return SIM_DEFAULTS[name]


def camera_delay():
    return load_results().get("camera", {}).get("camera_delay", 0.0)


# ============================== analysis (no robot needed) ==============================
def start_basis(s, tau):
    s = np.maximum(s, 0.0)
    return s - tau * (1 - np.exp(-s / tau))


def stop_basis(s, tau):
    s = np.maximum(s, 0.0)
    return tau * (1 - np.exp(-s / tau))


TAUS = np.arange(0.01, 0.6, 0.002)


def fit_lag(s, x, basis):
    """Best (V, tau, rms) for x = x0 + V * basis(s, tau): a first-order lag (simulator.py MOTOR_TAU) that starts
    at s = 0, from position samples x at times s. start_basis: from still to speed V. stop_basis: from V to still."""
    s, x = np.asarray(s, float), np.asarray(x, float)
    best = None
    for tau in TAUS:
        a = np.column_stack([np.ones_like(s), basis(s, tau)])
        coef = np.linalg.lstsq(a, x, rcond=None)[0]
        rms = float(np.sqrt(np.mean((a @ coef - x) ** 2)))
        if best is None or rms < best[2]:
            best = (float(coef[1]), float(tau), rms)
    return best


def friction_basis(s, f):
    s = np.maximum(s, 0.0)
    return (1 - np.exp(-f * s)) / f


def fit_friction(s, x):
    """Best (v0, friction, rms) for x = x0 + v0 * (1 - exp(-friction s)) / friction (simulator.py BALL_FRICTION)."""
    s, x = np.asarray(s, float), np.asarray(x, float)
    best = None
    for f in np.arange(0.05, 4.0, 0.01):
        a = np.column_stack([np.ones_like(s), friction_basis(s, f)])
        coef = np.linalg.lstsq(a, x, rcond=None)[0]
        rms = float(np.sqrt(np.mean((a @ coef - x) ** 2)))
        if best is None or rms < best[2]:
            best = (float(coef[1]), float(f), rms)
    return best


def kick_speed(s, x, friction):
    """Ball speed at s = 0 from distances x at times s, slowing down by friction."""
    a = np.column_stack([np.ones(len(s)), friction_basis(np.asarray(s, float), friction)])
    return float(np.linalg.lstsq(a, np.asarray(x, float), rcond=None)[0][1])


def separate(passes, fails):
    """(threshold, note): the value that best splits passed trials (at or below) from failed ones (above)."""
    passes, fails = sorted(passes), sorted(fails)
    if not passes and not fails:
        return None, "no trials"
    if not fails:
        return passes[-1], "never failed: the real limit is higher"
    if not passes:
        return fails[0], "always failed: the real limit is lower"
    values = sorted(set(passes + fails))
    cuts = [(a + b) / 2 for a, b in zip(values, values[1:])]
    wrong = lambda c: sum(p > c for p in passes) + sum(f <= c for f in fails)
    best = min(cuts, key=lambda c: (wrong(c), -c))
    return best, f"{wrong(best)} of {len(passes) + len(fails)} trials on the wrong side"


def spin_delay(angles, rates):
    """Camera delay in seconds from field bearings of a fixed goal (radians) seen while spinning at rates (rad/s).
    A late compass reading turns the bearing by rate * delay."""
    angles, rates = np.asarray(angles, float), np.asarray(rates, float)
    mean = math.atan2(np.sin(angles).mean(), np.cos(angles).mean())
    off = (angles - mean + math.pi) % (2 * math.pi) - math.pi
    rc = rates - rates.mean()
    return float(np.sum(rc * (off - off.mean())) / np.sum(rc * rc))


def ball_track(frames):
    """Array of (t, x, y): the ball centre in the robot frame turned by the compass (the field frame while the
    robot is still), at the time the picture was taken."""
    delay = camera_delay()
    out = [(f.t - delay, *rotate(ball_centre(f.ball), f.compass)) for f in frames if f.ball is not None]
    return np.array(out, float).reshape(-1, 3)


def ball_centre(nearest):
    """Ball centre from the nearest point of the ball that vision reports."""
    d = max(math.hypot(*nearest), 1e-6)
    return nearest[0] * (d + cfg.BALL_RADIUS) / d, nearest[1] * (d + cfg.BALL_RADIUS) / d


def smooth_velocity(track, k=3):
    v = np.full((len(track), 2), np.nan)
    for i in range(k, len(track) - k):
        dt = track[i + k, 0] - track[i - k, 0]
        if dt > 0:
            v[i] = (track[i + k, 1:] - track[i - k, 1:]) / dt
    return v


def line_velocity(seg):
    t = seg[:, 0] - seg[0, 0]
    return np.array([np.polyfit(t, seg[:, 1], 1)[0], np.polyfit(t, seg[:, 2], 1)[0]])


def ball_rolls(track, gap=0.15, k=3, n=6):
    """Splits a ball track into rolls between gaps and bounces. Returns (segments, bounces): each segment an
    array of (t, x, y); each bounce (speed into the wall, speed out of it) along the direction of the bounce,
    from n frames on each side of the frame where the ball is furthest into the wall."""
    pieces, start = [], 0
    for i in range(1, len(track) + 1):
        if i == len(track) or track[i, 0] - track[i - 1, 0] > gap:
            pieces.append(track[start:i])
            start = i
    segments, bounces = [], []
    for p in pieces:
        if len(p) < 4 * k + 2:
            continue
        v = smooth_velocity(p, k)
        speed = np.hypot(v[:, 0], v[:, 1])
        hits = []
        for i in range(2 * k, len(p) - 2 * k):
            a, b = v[i - k], v[i + k]
            if np.isnan(a).any() or np.isnan(b).any() or min(speed[i - k], speed[i + k]) < BALL_MIN_SPEED:
                continue
            turn = math.degrees(abs(wrap_pi(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]))))
            if turn > BALL_TURN_DEG and (not hits or i - hits[-1] > 4 * k):
                window = range(max(0, i - 2 * k), min(len(p), i + 2 * k + 1))
                hits.append(max(window, key=lambda j: p[j, 1:] @ (a / speed[i - k])))
        edges = [-1] + hits + [len(p)]
        segments += [p[lo + 1:hi] for lo, hi in zip(edges, edges[1:])]
        for h in hits:
            before, after = p[max(0, h - n):h], p[h + 1:h + 1 + n]
            if len(before) >= 4 and len(after) >= 4:
                vin, vout = line_velocity(before), line_velocity(after)
                d = vout - vin
                d /= max(np.hypot(*d), 1e-9)
                if -(vin @ d) > BALL_MIN_SPEED:
                    bounces.append((float(-(vin @ d)), float(vout @ d)))
    return [s for s in segments if len(s) >= 10 and np.hypot(*(s[-1, 1:] - s[0, 1:])) > 10], bounces


def roll_friction(seg):
    """(start speed, friction, rms) of one roll: distance along its own direction against time."""
    d = seg[-1, 1:] - seg[0, 1:]
    d /= np.hypot(*d)
    along = (seg[:, 1:] - seg[0, 1:]) @ d
    return fit_friction(seg[:, 0] - seg[0, 0], along)


# ============================== robot ==============================
def wheel_command(vx, vy, rot):
    """Wheel speeds for vx (right), vy (forward) and rot (turn left) in BASE_SPEEDs, mixed like motion.Mover."""
    x, y = rotate(field_to_robot((vx * B, vy * B), 0.0), math.radians(cfg.DRIVE_ANGLE_OFFSET))
    speeds = [m - rot * B for m in wheel_speeds(x, y, math.hypot(x, y))]
    biggest = max(abs(m) for m in speeds)
    if biggest > cfg.MOTOR_MAX:
        speeds = [m * cfg.MOTOR_MAX / biggest for m in speeds]
    return tuple(int(m) for m in speeds)


class Rig:
    """The real robot's parts, started like test_drive.py does."""

    def __init__(self, hw, camera=True, dribbler=False, kicker=False):
        from hardware import IMUThread, IRPCBThread, MotorThread, make_kicker
        cfg.WHEEL_ODOMETRY = True      # the motor thread then reads the encoders
        self.hw = hw
        self.camera = self.kicker = None
        self.imu = IMUThread()
        self.imu.start()
        give_up = time.monotonic() + 5.0
        while not self.imu.ready:
            if time.monotonic() > give_up:
                sys.exit("The IMU did not answer (check it with test_parts.py imu).")
            time.sleep(0.05)
        self.motors = MotorThread(hw.DRIVE_MOTORS, hw.DRIBBLER if dribbler else None, hw.DRIBBLER_SPEED)
        self.motors.compass = self.imu.compass
        self.motors.start()
        if camera:
            from vision import VisionThread
            self.camera = VisionThread(self.imu.compass)
            self.camera.start()
            time.sleep(2.0)
        if kicker:
            self.kicker = make_kicker(hw, IRPCBThread())      # the board's thread is not needed for kicking
            if self.kicker is None:
                sys.exit("This robot has no kicker (HAS_KICKER is False).")

    def ask(self, text, fake_action=None):
        return input(text + " ").strip().lower()

    def close(self):
        self.motors.stop()
        time.sleep(0.05)
        for d in self.motors.drivers:
            d.clear_faults()
        self.motors.running = False
        self.imu.running = False
        if self.camera is not None:
            self.camera.stop()
            self.camera.close()


class Recorder:
    """Drives the robot and records each control loop (Row) and each camera frame (Frame)."""

    def __init__(self, rig):
        self.rig = rig
        self.rows, self.frames = [], []
        self.running = True
        if rig.camera is not None:
            threading.Thread(target=self._camera, daemon=True).start()

    def _camera(self):
        last = -1
        while self.running:
            last, det = self.rig.camera.wait_new(last, timeout=0.5)
            if det is not None:
                goals = {c: None if g is None else (float(g.near[0]), float(g.near[1])) for c, g in det.goals.items()}
                self.frames.append(Frame(det.t, det.compass, None if det.ball is None else tuple(det.ball), goals,
                                         time.monotonic()))

    def drive(self, seconds, vx=0.0, vy=0.0, rot=0.0, until=None):
        """Sends the command for seconds or until until() is true, recording. Returns (start, end) times."""
        m = self.rig.motors
        m.set(wheel_command(vx, vy, rot))
        start = next_loop = time.monotonic()
        while time.monotonic() - start < seconds:
            self.rows.append(Row(time.monotonic(), (vx, vy, rot), self.rig.imu.compass(), tuple(m.odometry.vel),
                                 (m.odometry.x, m.odometry.y)))
            if until is not None and until():
                break
            next_loop += LOOP
            time.sleep(max(0.0, next_loop - time.monotonic()))
        return start, time.monotonic()

    def stop(self, seconds=SETTLE):
        return self.drive(seconds)

    def frames_between(self, t0, t1):
        """Frames whose picture was taken between t0 and t1."""
        delay = camera_delay()
        return [f for f in self.frames if t0 <= f.t - delay <= t1]

    def rows_between(self, t0, t1):
        return [r for r in self.rows if t0 <= r.t <= t1]

    def close(self):
        self.running = False


def heading_track(rows):
    t = np.array([r.t for r in rows])
    return t, np.unwrap(np.array([r.compass for r in rows]))


def encoder_fix():
    """Encoder distance correction from the drive test (camera cm / encoder cm), 1 before it has run."""
    odom = load_results().get("drive", {}).get("robot_config", {}).get("ODOM_CM_PER_UNIT")
    return odom / cfg.ODOM_CM_PER_UNIT if odom else 1.0


def robot_velocity(row, fix=1.0):
    """Encoder velocity in the robot frame (x right, y forward), cm/s, times fix."""
    x, y = rotate(row.odom_vel, -row.compass)
    return x * fix, y * fix


def ball_lost(frames):
    """True once LOST_FRAMES frames in a row see the ball away from the dribbler."""
    run = 0
    for f in frames:
        run = run + 1 if f.ball is not None and math.hypot(*f.ball) > LOST_DIST else 0
        if run >= LOST_FRAMES:
            return True
    return False


def front_goal(frames):
    """Colour of the goal straight ahead in most frames, or None."""
    votes = {}
    for f in frames:
        for c, near in f.goals.items():
            if near is not None and near[1] > 0 and abs(near[0]) < near[1]:
                votes[c] = votes.get(c, 0) + 1
    return max(votes, key=votes.get) if votes else None


def goal_distance(frames, colour):
    """[(time the picture was taken, cm to the goal)]."""
    delay = camera_delay()
    return [(f.t - delay, math.hypot(*f.goals[colour])) for f in frames if f.goals.get(colour) is not None]


# ============================== tests ==============================
def test_camera(rig, args):
    rig.ask("Put the robot anywhere with a goal in view and room to spin, then press Enter.", "place_centre")
    rec = Recorder(rig)
    t0, t1 = rec.stop(CAMERA_STILL_TIME)
    still = [f for f in rec.frames if t0 <= f.t <= t1]
    if len(still) < 10:
        sys.exit("The camera sent almost no frames. Check it with test_camera.py.")
    fps = (len(still) - 1) / (still[-1].t - still[0].t)
    processing = float(np.median([f.recv - f.t for f in still]))
    angles, rates = [], []
    for rot in (CAMERA_SPIN, -CAMERA_SPIN):
        a, b = rec.drive(CAMERA_SPIN_TIME, rot=rot)
        rec.stop()
        t, h = heading_track(rec.rows_between(a, b))
        rate_t, rate = (t[1:] + t[:-1]) / 2, np.diff(h) / np.maximum(np.diff(t), 1e-3)
        for f in rec.frames:
            if a + 0.5 <= f.t <= b:          # after the speed-up
                for near in f.goals.values():
                    if near is not None:
                        fx, fy = rotate(near, f.compass)
                        angles.append(math.atan2(fy, fx))
                        rates.append(float(np.interp(f.t, rate_t, rate)))
    rec.close()
    if len(angles) < 20:
        sys.exit("Saw too few goals while spinning: put the robot where a goal is in view.")
    delay = spin_delay(angles, rates)
    every = max(1, round(1.0 / (fps * SIM_DT)))
    print(f"\nCamera: {fps:.1f} frames per second, frame ready for the strategy {processing * 1000:.0f} ms after it "
          f"arrived, compass read {delay * 1000:.0f} ms after the picture was taken. CAMERA_EVERY {every}.")
    save_results("camera", {"fps": fps, "processing_delay": processing, "camera_delay": delay,
                            "sim": {"CAMERA_EVERY": every}})


def test_turn(rig, args):
    rig.ask("Put the robot where it can spin on the spot, then press Enter.", "place_centre")
    rec = Recorder(rig)
    rec.stop(0.3)
    runs = []
    for level in TURN_LEVELS:
        for sign in (1, -1):
            a, b = rec.drive(TURN_TIME, rot=sign * level)
            c, d = rec.stop()
            t, h = heading_track(rec.rows_between(a - 0.1, d))
            h = sign * (h - h[0])
            moving = t <= b
            w, tau_up, _ = fit_lag(t[moving] - a, h[moving], start_basis)
            _, tau_down, _ = fit_lag(t[~moving] - b, h[~moving], stop_basis)
            runs.append({"level": level, "dir": "left" if sign > 0 else "right", "rad_s": w,
                         "tau_up": tau_up, "tau_down": tau_down})
            print(f"turn {level:.2f} BASE_SPEED {runs[-1]['dir']:5}: {w:5.2f} rad/s, "
                  f"speed-up {tau_up * 1000:.0f} ms, slow-down {tau_down * 1000:.0f} ms")
    rec.close()
    top_spin = float(np.median([r["rad_s"] for r in runs if r["level"] == 1.0]))
    tau = float(np.median([r[k] for r in runs for k in ("tau_up", "tau_down")]))
    per_level = {str(lv): float(np.median([r["rad_s"] for r in runs if r["level"] == lv])) for lv in TURN_LEVELS}
    print(f"\nTOP_SPIN {top_spin:.2f} rad/s at 1 BASE_SPEED of turning, turning lag {tau * 1000:.0f} ms.")
    print("rad/s per level: " + ", ".join(f"{lv}: {w:.2f}" for lv, w in per_level.items()) +
          "  (the sim makes this proportional to the level)")
    save_results("turn", {"runs": runs, "rad_s_per_level": per_level, "turn_tau": tau, "sim": {"TOP_SPIN": top_spin}})


def test_drive(rig, args):
    rig.ask("Put the robot just in front of one goal, facing the other goal down the middle of the field, "
            "then press Enter. It drives towards the far goal and back, 3 times.", "place_own_goal")
    rec = Recorder(rig)
    rec.stop(0.5)
    colour = front_goal(rec.frames)
    if colour is None:
        sys.exit("No goal seen straight ahead. Face the robot at the far goal.")
    start_d = float(np.median([d for _, d in goal_distance(rec.frames[-10:], colour)]))
    print(f"Driving towards the {colour} goal, {start_d:.0f} cm away.")
    lead = known("MOTOR_TAU") + camera_delay() + 0.05
    runs = []
    for level in DRIVE_LEVELS:
        speed_guess = level * known("TOP_SPEED")
        o = rig.motors.odometry
        start = (o.x, o.y)
        driven = lambda: math.hypot(o.x - start[0], o.y - start[1])
        room = start_d - DRIVE_STOP_GAP - speed_guess * lead    # also stops on the encoders if the goal is lost
        near_goal = lambda: driven() >= room or any(d - speed_guess * lead <= DRIVE_STOP_GAP
                                                    for _, d in goal_distance(rec.frames[-1:], colour))
        a, b = rec.drive(DRIVE_MAX_TIME, vy=level, until=near_goal)
        c, d = rec.stop(DRIVE_COAST)
        track = np.array(goal_distance(rec.frames_between(a - 0.2, d), colour), float).reshape(-1, 2)
        rows = rec.rows_between(a - 0.1, d)
        start, out = (o.x, o.y), driven()
        back_home = lambda: driven() >= out or any(d >= start_d - 5 for _, d in goal_distance(rec.frames[-1:], colour))
        rec.drive(3 * DRIVE_MAX_TIME, vy=-DRIVE_BACK_SPEED, until=back_home)
        rec.stop(1.0)
        if len(track) < 10:
            print(f"speed {level}: too few frames with the goal in view, skipped")
            continue
        x = track[0, 1] - track[:, 1]
        moving = track[:, 0] <= b
        v, tau_up, rms_up = fit_lag(track[moving, 0] - a, x[moving], start_basis)
        v_stop, tau_down, rms_down = fit_lag(track[~moving, 0] - b, x[~moving], stop_basis)
        rt = np.array([r.t for r in rows])
        fwd = np.array([robot_velocity(r)[1] for r in rows])
        enc_cm = float(np.sum(fwd[1:] * np.diff(rt)))
        cam_cm = float(x[-1] - x[0])
        up = (rt >= a) & (rt <= b)
        slip = None
        if up.sum() > 5:
            # encoder speed = A - B exp(-s / tau): the wheels start at A - B = slip * A, the robot at 0
            coef = np.linalg.lstsq(np.column_stack([np.ones(up.sum()), -np.exp(-(rt[up] - a) / tau_up)]),
                                   fwd[up], rcond=None)[0]
            slip = float(1 - coef[1] / coef[0]) if coef[0] > 1 else None
        runs.append({"level": level, "cm_s": v, "tau_up": tau_up, "tau_down": tau_down, "stop_cm": v_stop * tau_down,
                     "camera_cm": cam_cm, "encoder_cm": enc_cm, "enc_slip": slip, "fit_rms": max(rms_up, rms_down)})
        print(f"speed {level:.2f} BASE_SPEED: {v:5.0f} cm/s, speed-up {tau_up * 1000:.0f} ms, slow-down "
              f"{tau_down * 1000:.0f} ms, {v_stop * tau_down:.1f} cm to stop, "
              f"camera {cam_cm:.0f} cm vs encoders {enc_cm:.0f} cm")
    rec.close()
    if not runs:
        sys.exit("No usable runs.")
    one = [r for r in runs if r["level"] == 1.0] or runs
    top_speed = float(np.median([r["cm_s"] / r["level"] for r in one]))
    tau = float(np.median([r[k] for r in runs for k in ("tau_up", "tau_down")]))
    slips = [r["enc_slip"] for r in runs if r["enc_slip"] is not None]
    enc = sum(r["encoder_cm"] for r in runs)
    sim = {"TOP_SPEED": top_speed, "MOTOR_TAU": tau}
    if slips:
        sim["ENC_SLIP"] = float(min(max(np.median(slips), 0.0), 1.0))
    odom = cfg.ODOM_CM_PER_UNIT * sum(r["camera_cm"] for r in runs) / enc if enc > 1 else None
    print(f"\nTOP_SPEED {top_speed:.0f} cm/s at 1 BASE_SPEED, MOTOR_TAU {tau:.3f} s "
          f"(top acceleration about {top_speed / tau:.0f} cm/s^2 at 1 BASE_SPEED).")
    print("cm/s per level: " + ", ".join(f"{r['level']}: {r['cm_s']:.0f}" for r in runs) +
          "  (the sim makes this proportional to the level)")
    if odom is not None:
        print(f"Encoders vs camera distance: ODOM_CM_PER_UNIT {odom:.4g} (robot_config now {cfg.ODOM_CM_PER_UNIT:.4g})")
    save_results("drive", {"runs": runs, "goal": colour, "sim": sim, "robot_config": {"ODOM_CM_PER_UNIT": odom}})


def dribble_trial(rig, rec, kind, level, sign):
    """One trial with the ball in the dribbler. Returns (kept the ball, sideways cm/s or spin rad/s while moving)."""
    n0 = len(rec.rows)
    if kind == "spin":
        def done():
            h = np.unwrap([r.compass for r in rec.rows[n0:]])
            return len(h) > 1 and abs(h[-1] - h[0]) >= 2 * math.pi
        a, b = rec.drive(2 * DRIBBLE_TRIAL_MAX_TIME, rot=sign * level, until=done)
    else:
        o = rig.motors.odometry
        start = (o.x, o.y)
        done = lambda: math.hypot(o.x - start[0], o.y - start[1]) >= DRIBBLE_TRIAL_CM
        vx, vy = (sign * level, 0.0) if kind == "side" else (0.0, -sign * level)
        a, b = rec.drive(DRIBBLE_TRIAL_MAX_TIME, vx=vx, vy=vy, until=done)
    c, d = rec.stop(DRIBBLE_WATCH)
    rows = rec.rows_between(a, b)
    half = rows[len(rows) // 2:]          # after the speed-up
    if len(half) < 2:
        speed = 0.0
    elif kind == "spin":
        t, h = heading_track(half)
        speed = float(abs(h[-1] - h[0]) / (t[-1] - t[0]))
    else:
        fix = encoder_fix()
        speed = float(np.mean([max(abs(v[0]), -v[1]) for v in (robot_velocity(r, fix) for r in half)]))
    return not ball_lost(rec.frames_between(a, d)), speed


def dribble_kind(rig, rec, kind, levels):
    """Trials at rising levels until the ball is lost, then DRIBBLE_BISECT trials between the last kept level and
    the first lost one. Returns the trials."""
    trials = []
    unit = "rad/s" if kind == "spin" else "cm/s"

    def level_kept(level):
        kept_all = True
        for sign in (1, -1):         # there and back, so the robot ends where it started
            kept, speed = dribble_trial(rig, rec, kind, level, sign)
            counts = kind != "back" or sign > 0      # the way back of a backwards trial drives forwards
            if counts:
                trials.append({"level": level, "sign": sign, "kept": kept, "speed": speed})
                kept_all = kept_all and kept
                print(f"{kind} {level:.3f} BASE_SPEED {'+' if sign > 0 else '-'}: {speed:.1f} {unit}, "
                      f"{'kept the ball' if kept else 'LOST the ball'}")
            if not kept:
                rig.ask("Put the ball back in the dribbler (robot in free space), then press Enter.", "place_ball")
        return kept_all

    low = high = None
    for level in levels:
        if level_kept(level):
            low = level
        else:
            high = level
            break
    if low is not None and high is not None:
        for _ in range(DRIBBLE_BISECT):
            mid = (low + high) / 2
            if level_kept(mid):
                low = mid
            else:
                high = mid
    return trials


def test_dribble(rig, args):
    rig.motors.set_dribbler(True)
    rig.ask("Dribbler on. Put the ball in the dribbler, with ~60 cm free all round the robot, then press Enter.",
            "place_ball")
    rec = Recorder(rig)
    rec.stop(0.5)
    results = {}
    for kind, levels in (("spin", DRIBBLE_SPIN_LEVELS), ("side", DRIBBLE_SIDE_LEVELS), ("back", DRIBBLE_SIDE_LEVELS)):
        trials = dribble_kind(rig, rec, kind, levels)
        limit, note = separate([t["speed"] for t in trials if t["kept"]], [t["speed"] for t in trials if not t["kept"]])
        results[kind] = {"trials": trials, "limit": limit, "note": note}
        print(f"{kind} limit: {limit:.2f} ({note})\n")
    rec.close()
    rig.motors.set_dribbler(False)
    sim = {"DRIBBLE_MAX_SPIN": results["spin"]["limit"],
           "DRIBBLE_MAX_SIDE": min(results["side"]["limit"], results["back"]["limit"])}  # one sim limit for both
    save_results("dribble", {**results, "sim": sim})


def test_catch(rig, args):
    rig.motors.set_dribbler(True)
    rec = Recorder(rig)
    caught, bounced, trials = [], [], []
    print("Dribbler on. Roll the ball straight at the dribbler from ~1 m away, slow at first, then faster each time.")
    while True:
        if rig.ask("Press Enter, then roll the ball (d + Enter = done).", "roll_at_robot") == "d":
            break
        n0 = len(rec.frames)
        close = lambda f: f.ball is not None and math.hypot(*f.ball) < CATCH_ARRIVE
        rec.drive(CATCH_TIMEOUT, until=lambda: any(close(f) for f in rec.frames[n0:]))
        frames = rec.frames[n0:]
        hit = next((i for i, f in enumerate(frames) if close(f)), None)
        if hit is None:
            print("The ball did not reach the dribbler (or the camera lost it).")
            continue
        rec.stop(CATCH_WAIT)
        frames = rec.frames[n0:]
        approach = [f for f in frames[:hit] if f.ball is not None and
                    CATCH_APPROACH[0] <= math.hypot(*f.ball) <= CATCH_APPROACH[1]][-6:]
        if len(approach) < 3:
            print("Too few frames of the rolling ball: roll it from further away.")
            continue
        t = np.array([f.t for f in approach])
        speed = float(-np.polyfit(t - t[0], [math.hypot(*f.ball) for f in approach], 1)[0])
        kept = not ball_lost(frames[hit:])
        (caught if kept else bounced).append(speed)
        trials.append({"speed": speed, "caught": kept})
        print(f"ball at {speed:.0f} cm/s: {'CAUGHT' if kept else 'bounced off'}")
        if kept:
            rig.ask("Take the ball out of the dribbler, then press Enter.", "take_ball")
    rec.close()
    rig.motors.set_dribbler(False)
    limit, note = separate(caught, bounced)
    print(f"\nDRIBBLE_CATCH_SPEED {limit if limit is None else round(limit)} cm/s ({note})")
    save_results("catch", {"trials": trials, "note": note, "sim": {} if limit is None else {"DRIBBLE_CATCH_SPEED": limit}})


def test_ball(rig, args):
    rig.ask("Put the robot still about 50 cm from a wall, facing it. Press Enter.", "place_wall")
    rec = Recorder(rig)
    rolls, bounces = [], []
    while True:
        if rig.ask(f"Press Enter, then within {BALL_RECORD_TIME:.0f} s roll the ball past the robot into the wall, "
                   "so it bounces back (d + Enter = done).", "roll_at_wall") == "d":
            break
        a, b = rec.stop(BALL_RECORD_TIME)
        segs, bnc = ball_rolls(ball_track(rec.frames_between(a, b)))
        for s in segs:
            v0, fric, rms = roll_friction(s)
            if v0 > 2 * BALL_MIN_SPEED and rms < 2.0:
                rolls.append({"v0": v0, "friction": fric, "rms": rms})
                print(f"roll from {v0:.0f} cm/s: friction {fric:.2f} /s")
        for vin, vout in bnc:
            bounces.append({"in": vin, "out": vout})
            print(f"bounce: {vin:.0f} cm/s in, {vout:.0f} cm/s out = {vout / vin:.2f}")
    rec.close()
    sim = {}
    if rolls:
        sim["BALL_FRICTION"] = float(np.median([r["friction"] for r in rolls]))
    if bounces:
        sim["BALL_BOUNCE"] = float(np.median([b["out"] / b["in"] for b in bounces]))
    print(f"\n{sim}  ({len(rolls)} rolls, {len(bounces)} bounces)")
    save_results("ball", {"rolls": rolls, "bounces": bounces, "sim": sim})


def test_kick(rig, args):
    pulses = [min(p, MAX_KICK_PULSE) for p in args.pulses]
    friction = known("BALL_FRICTION")
    rig.motors.set_dribbler(True)
    rec = Recorder(rig)
    table = []
    for pulse in pulses:
        for _ in range(KICK_REPEATS):
            rig.ask(f"Put the ball in the dribbler, room ahead, then press Enter to kick with {pulse} s.", "place_ball")
            rec.stop(0.5)
            while not rig.kicker.ready():
                time.sleep(0.05)
            rig.kicker.pulse = pulse
            rig.kicker.kick()
            t0 = time.monotonic()
            rec.stop(KICK_RECORD)
            pts = [(f.t - camera_delay() - t0, math.hypot(*f.ball)) for f in rec.frames_between(t0, t0 + KICK_FIT_TIME)
                   if f.ball is not None and math.hypot(*f.ball) > LOST_DIST]
            if len(pts) < 4:
                print(f"pulse {pulse}: the camera saw the ball in too few frames")
                continue
            s, x = zip(*pts)
            table.append({"pulse": pulse, "cm_s": kick_speed(s, x, friction)})
            print(f"pulse {pulse} s: ball {table[-1]['cm_s']:.0f} cm/s")
    rec.close()
    rig.motors.set_dribbler(False)
    per = {p: float(np.median([k["cm_s"] for k in table if k["pulse"] == p])) for p in sorted(set(pulses))
           if any(k["pulse"] == p for k in table)}
    sim = {}
    if per:
        sim["KICK_SPEED"] = float(np.interp(rig.hw.KICK_PULSE, list(per), list(per.values())))
        print(f"\nKICK_SPEED {sim['KICK_SPEED']:.0f} cm/s at the robot's KICK_PULSE {rig.hw.KICK_PULSE} s")
    save_results("kick", {"kicks": table, "per_pulse": {str(p): v for p, v in per.items()}, "sim": sim})


def report(args):
    data = load_results()
    if not data:
        sys.exit(f"Nothing measured yet ({RESULTS_FILE} not found).")
    print("\n# ---- simulator.py (measured on the robot) ----")
    for test, values in data.items():
        for name, value in values.get("sim", {}).items():
            text = f"{value:.4g}" if isinstance(value, float) else str(value)
            print(f"{name} = {text:<10} # was {SIM_DEFAULTS[name]}; {test} test {values.get('measured_at', '')}")
    if "camera" in data:
        c = data["camera"]
        print(f"# camera delay, not in the sim: picture -> compass {c['camera_delay'] * 1000:.0f} ms, "
              f"then {c['processing_delay'] * 1000:.0f} ms vision")
    lines = [f"{n} = {v:.6g}" for values in data.values() for n, v in values.get("robot_config", {}).items()
             if v is not None]
    if lines:
        print("\n# ---- robot_config.py ----\n" + "\n".join(lines))


TESTS = {"camera": test_camera, "turn": test_turn, "drive": test_drive, "dribble": test_dribble,
         "catch": test_catch, "ball": test_ball, "kick": test_kick}
NEEDS = {"turn": {"camera": False}, "dribble": {"dribbler": True}, "catch": {"dribbler": True},
         "kick": {"dribbler": True, "kicker": True}}


def main():
    parser = argparse.ArgumentParser(description="Measure the robot's physics for simulator.py.")
    parser.add_argument("test", choices=list(TESTS) + ["all", "report"])
    parser.add_argument("--goalie", action="store_true", help="DefenseRobot motors")
    parser.add_argument("--fake", action="store_true", help="a made-up robot, no hardware")
    parser.add_argument("--pulses", type=lambda s: [float(p) for p in s.split(",")], default=list(KICK_PULSES))
    args = parser.parse_args()
    if args.test == "report":
        return report(args)
    hw = cfg.DefenseRobot if args.goalie else cfg.AttackRobot
    for name in (list(TESTS) if args.test == "all" else [args.test]):
        need = {"camera": True, "dribbler": False, "kicker": False, **NEEDS.get(name, {})}
        if args.fake:
            from fake_robot import FakeRig
            rig = FakeRig(hw, **need)
        else:
            rig = Rig(hw, **need)
        print(f"\n===== {name} =====")
        try:
            TESTS[name](rig, args)
        except KeyboardInterrupt:
            print("\nStopped.")
            return
        finally:
            rig.close()
    report(args)


if __name__ == "__main__":
    main()
