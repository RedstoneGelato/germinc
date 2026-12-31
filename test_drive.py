"""Try the robot from a web page with two tabs.

    python3 test_drive.py attack                  striker. Then open http://localhost:8000 on the Pi (VNC)
    python3 test_drive.py defense                 goalie
    python3 test_drive.py attack --host 0.0.0.0   also reachable from a laptop: http://<address of the Pi>:8000
    python3 test_drive.py --fake                  no robot needed, to try the page on a PC
    python3 test_drive.py attack --int            international field and strategy (strategy_int.py)

Tab "Human control": drive by hand, to tune speeds, turning, the dribbler and the kicker.
Tab "Strategy": the camera picture with everything the robot sees and wants drawn on it, the field from above, and all
settings of the strategy, to change while it runs. It needs a real robot with camera and IMU.

Stop the normal robot program first (it uses the same motors). Put the robot on a stand for the first try.
The robot stops by itself when the page stops sending commands for STOP_AFTER seconds (page closed, Wi-Fi lost).
With --host 0.0.0.0 anyone on the same network can drive the robot, so only use it on a network you trust.
The camera needs robot_vision_config.json (test_camera.py).
Nothing is saved: copy the numbers you like into robot_config.py and the strategy file.

Autonomous (Strategy tab): lets the strategy's wheel, dribbler and kick commands reach the robot, scaled by the speed
limit. It switches off again on STOP, Space, the other tab, closing the page or Wi-Fi loss.
Point the robot at the attack goal first, like putting it down at kick-off.

Contents:
  1. Stand-ins for the hardware (--fake)
  2. DriveBot: the robot program's Robot. It thinks while the Strategy tab is open, but only drives with Autonomous on
  3. The camera picture with everything drawn on it
  4. The field from above
  5. The numbers under the pictures
  6. Settings: finds the settings in the strategy files and changes them while the robot runs
  7. The commands from the page
  8. The web server
  9. Starting and stopping
  10. The page (HTML and JavaScript)
"""
import argparse
import ast
import json
import math
import os
import re
import sys
import threading
import time
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

if "--int" in sys.argv:      # must come first: the imports below then get the international field and strategy
    import field_int
    field_int.install_international()

import field  # noqa: E402
import robot_config as cfg  # noqa: E402
from common import LedCalibrator, Robot, TickGuard, keep_rate  # noqa: E402
from motion import Mover, wheel_speeds  # noqa: E402
from utils import clamp, other_goal, rotate, wrap_pi  # noqa: E402
from world import World  # noqa: E402

STOP_AFTER = 0.3          # seconds without a command from the page before the motors are stopped
MAX_SPEED = 1.5           # top of the speed slider, as a multiple of BASE_SPEED (same as MOTOR_MAX)
MAX_KICK_PULSE = 0.1      # seconds. Longer pulses can overheat the solenoid, so the page cannot ask for more
MAX_DRIBBLER = 546133333  # the motor drivers' own speed limit (MOTOR_SPEED_LIMIT in hardware.py)
STUCK_AFTER = 0.5         # s without a finished loop before Autonomous is switched off (a setting made it too slow)
FIELD_SCALE = 2.5         # field picture pixels per cm

motors = None             # set in main()
ir_pcb = None
kicker = None
imu = None
camera = None             # vision.VisionThread, or None when the camera did not start
drive = None              # DriveBot when the strategy can run (real robot, camera and IMU started)
guard = None              # TickGuard around the role's Brain, with drive
settings = None           # Settings, with drive
last_command = 0.0        # time.monotonic() of the newest command from the page
problems = []             # parts that did not start, shown at the top of the page


# ======== 1. Stand-ins for the hardware (--fake)

class FakeMotors:
    """Stands in for hardware.MotorThread with --fake."""
    has_dribbler = True
    dribbler_on_speed = 200000000
    drivers = ()
    speeds = (0, 0, 0, 0)
    dribbler_speed = 0

    def set(self, speeds):
        self.speeds = tuple(speeds)

    def set_dribbler(self, on):
        self.dribbler_speed = self.dribbler_on_speed if on else 0

    def stop(self):
        self.speeds = (0, 0, 0, 0)
        self.dribbler_speed = 0


class FakeKicker:
    """Stands in for hardware.Kicker with --fake."""
    pulse = 0.05

    def ready(self):
        return True

    def kick(self):
        print(f"KICK for {self.pulse} s")
        return True


class FakeCamera:
    """Stands in for vision.VisionThread with --fake: one grey picture with an orange square."""

    def __init__(self):
        picture = np.full((240, 240, 3), 70, np.uint8)
        picture[100:140, 100:140] = (0, 140, 255)
        self.cond = threading.Lock()
        self.last_res = SimpleNamespace(frame=picture)
        self.fps = 0.0

    def stop(self):
        pass

    def close(self):
        pass


# ======== 2. DriveBot

class DriveBot(Robot):
    """The robot program's Robot, built from the parts test_drive already started (like SimBot in the simulator).
    The Brain ticks while the Strategy tab is open; its commands only reach the motors while auto is on."""
    auto = False
    turn_on = False           # set by the page, switched on in the main loop between two ticks
    watched = False           # True = the Strategy tab is open
    speed_limit = 0.5         # autonomous wheel speeds are multiplied by this
    intent_kick = False
    last_error = ""           # the newest message about a crash of the strategy

    def __init__(self, hw, motors, ir_pcb, kicker, imu, vision):
        from hardware import ColourPCBThread
        from world import LocalisationThread
        self.hw, self.motors, self.ir_pcb, self.kicker = hw, motors, ir_pcb, kicker
        self.imu, self.vision = imu, vision
        self.lock = threading.Lock()
        self.pcb = ColourPCBThread()
        self.pcb.start()
        self.comms = make_comms(hw)
        self.attack = "yellow"
        self.loc = LocalisationThread(vision, lambda: self.attack)
        self.loc.start()
        self.world, self.mover = World(), Mover()
        self.leds = LedCalibrator(self.pcb)
        self.last_step = time.monotonic()
        self.was_watched = False

    def actuate(self, speeds, dribbler_on, kick):
        self.intent_kick = kick
        with self.lock:
            if self.auto:
                super().actuate([int(s * self.speed_limit) for s in speeds], dribbler_on, kick)

    def set_auto(self, on):
        if on:
            self.turn_on = not self.auto
            return
        with self.lock:
            was_on = self.auto
            self.auto = self.turn_on = False
        if was_on:
            self.motors.stop()

    def stop_if_stuck(self):
        """Called for every command from the page: a strategy that hangs must not leave the wheels turning."""
        if self.auto and time.monotonic() - self.last_step > STUCK_AFTER:
            print("The strategy takes too long: Autonomous switched off. Undo the last setting")
            self.set_auto(False)

    def step(self, guard):
        """One control loop: switch auto on if asked, then one Brain tick."""
        self.last_step = time.monotonic()
        if not self.auto:
            self.leds.step(self.pcb.snapshot())     # what the robot does while paused, so line sensing is tuned
        if not self.watched:                        # human control: the strategy does not think at all
            self.was_watched = False
            self.comms.my_state.update(guard.brain.idle_state)
            return
        if self.turn_on or not self.was_watched:
            self.world.reset()
            guard.brain.strategy.reset()
            self.mover.reset()
            self.was_watched = True
        if self.turn_on:
            self.imu.zero()        # the robot faces the attack goal when auto is switched on
            self.loc.relocalise()
            with self.lock:
                self.auto, self.turn_on = self.turn_on, False
        guard.tick(False)

    def log(self, text):
        """TickGuard's messages: printed, and a crash is also shown on the page."""
        print(text)
        if "crashed" in text:
            self.last_error = text.splitlines()[0]

    def stop_threads(self):
        for thread in (self.loc, self.pcb):
            thread.running = False
        self.comms.stop()


def make_comms(hw):
    try:
        from comms import TeammateLinkThread
        comms = TeammateLinkThread(hw.ROBOT_ID)
        comms.start()
        return comms
    except OSError as e:
        print(f"No teammate link ({e!r}): the strategy plays as if alone")
        return SimpleNamespace(my_state={}, teammate=lambda: None, stop=lambda: None)


# ======== 3. The camera picture

GOAL_BGR = {"yellow": (0, 255, 255), "blue": (255, 140, 0)}
BALL_BGR, TARGET_BGR, HEADING_BGR, ESCAPE_BGR = (0, 140, 255), (255, 255, 0), (120, 255, 120), (255, 80, 200)
OPPONENT_BGR, MATE_BGR = (0, 0, 255), (255, 255, 255)


def jpeg(img):
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return data.tobytes() if ok else None


def label(img, text, at, colour):
    x, y = at
    cv2.putText(img, text, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)


def camera_jpeg(camera, drive, guard):
    """The newest camera picture as JPEG bytes, with what the robot sees and wants drawn on, or None.
    drive = None: only the picture."""
    if camera is None:
        return None
    with camera.cond:
        result, det = camera.last_res, getattr(camera, "detections", None)
    if result is None:
        return None
    img = result.frame.copy()
    if drive is not None and det is not None:
        draw_view(img, camera.rv, det, drive, guard.brain)
    return jpeg(img)


def draw_view(img, rv, det, drive, brain):
    """Draws on the camera picture: this frame's detections, what the robot remembers or works out from its
    position (thin, marked), and where the strategy wants to go and face."""
    w, pose = drive.world, drive.loc.get()
    heading = det.compass + pose.dh
    table = rv.mirror_table
    reach = float(table[1][-1]) if table is not None else None
    height, width = img.shape[:2]

    def px(p, field_aligned=False):
        """Pixel of a point in cm (robot frame, or field-aligned and robot-centred). far = pulled in to the edge."""
        x, y = rotate(p, -heading) if field_aligned else (float(p[0]), float(p[1]))
        d, far = math.hypot(x, y), False
        if reach and d > reach:
            x, y, far = x * reach / d, y * reach / d, True
        u, v = (float(a) for a in rv.to_px(x, y))
        if not (0 <= u < width and 0 <= v < height):
            u, v, far = min(max(u, 0), width - 1), min(max(v, 0), height - 1), True
        return (int(round(u)), int(round(v))), far

    centre = px((0, 0))[0]
    if det.hull_px is not None:
        cv2.polylines(img, [det.hull_px], True, (0, 160, 0), 1)
    for p in det.line_pts:
        cv2.circle(img, px(p)[0], 1, (255, 0, 255), -1)
    cz = cfg.CAPTURE_ZONE
    cv2.rectangle(img, px((cz[0], cz[3]))[0], px((cz[1], cz[2]))[0], (255, 255, 0), 1)

    sources = (w.goal_source or "-/-").split("/")
    for goal, source, colour, name in zip((w.attack_goal, w.own_goal), sources,
                                          (drive.attack, other_goal(drive.attack)), ("attack", "own")):
        if goal is None:
            continue
        at, far = px(goal.centre, True)
        seen = source == "cam"
        cv2.drawMarker(img, at, GOAL_BGR[colour], cv2.MARKER_CROSS if seen else cv2.MARKER_DIAMOND, 14, 2 if seen else 1)
        label(img, f"{name} goal" + ("" if seen else " (from pos)") + (" >" if far else ""), at, GOAL_BGR[colour])

    for o in det.obstacles:
        o_centre = o.centre if getattr(o, "centre", None) is not None else o.near
        at, _ = px(o_centre)
        edge, _ = px((o_centre[0] + cfg.ROBOT_RADIUS, o_centre[1]))
        cv2.circle(img, at, max(3, int(math.hypot(edge[0] - at[0], edge[1] - at[1]))), OPPONENT_BGR, 2)
        label(img, "robot", at, (80, 80, 255))
    if pose.confident:
        for places, colour, name in ((w.opponents, OPPONENT_BGR, "opp"), ([w.mate_pos], MATE_BGR, "mate")):
            for o in places:
                if o is not None:
                    at, far = px((o[0] - pose.x, o[1] - pose.y), True)
                    cv2.circle(img, at, 8, colour, 1)
                    if far:
                        label(img, name + " >", at, colour)

    if w.ball is not None:
        at, far = px(w.ball, True)
        seen = w.ball_source == "cam"
        cv2.circle(img, at, 7, BALL_BGR, 2 if seen else 1)
        label(img, "ball" + ("" if seen else f" ({w.ball_source})") + (" >" if far else ""), at, BALL_BGR)

    cv2.arrowedLine(img, centre, px((0, 15))[0], (0, 255, 0), 1, tipLength=0.3)
    action = getattr(brain, "action", None)
    if action is not None and getattr(brain, "desired_pos", None) is not None:
        at, far = px(brain.desired_pos, True)
        cv2.arrowedLine(img, centre, at, TARGET_BGR, 2, tipLength=0.15)
        cv2.circle(img, at, 5, TARGET_BGR, 1)
        label(img, "target" + (" >" if far else ""), at, TARGET_BGR)
        turn = wrap_pi(action.facing - heading)
        cv2.arrowedLine(img, centre, px((-25 * math.sin(turn), 25 * math.cos(turn)))[0], HEADING_BGR, 1,
                        tipLength=0.25)
    line = getattr(brain, "line", None)
    if line is not None and line.on_line and line.escape is not None:
        cv2.arrowedLine(img, centre, px((30 * line.escape[0], 30 * line.escape[1]), True)[0], ESCAPE_BGR, 2,
                        tipLength=0.25)

    label(img, f"AUTO {drive.speed_limit:.0%} speed" if drive.auto else "strategy shown, not driving", (-2, 20),
          (80, 80, 255) if drive.auto else (230, 230, 230))
    label(img, brain.strategy.state + ("  KICK" if drive.intent_kick else ""), (-2, 34), (230, 230, 230))


# ======== 4. The field from above

def fpx(x, y):
    """The pixel of a place on the field. The picture goes from wall to wall."""
    return int((x + field.WALL_W / 2) * FIELD_SCALE), int((field.WALL_L / 2 - y) * FIELD_SCALE)


def empty_field():
    img = np.full((int(field.WALL_L * FIELD_SCALE), int(field.WALL_W * FIELD_SCALE), 3), (40, 110, 40), np.uint8)
    for segments, colour, width in ((field.black_line_segments(), (20, 20, 20), field.BLACK_LINE_W),
                                    (field.white_line_segments(), (255, 255, 255), field.LINE_W)):
        for a, b in segments:
            cv2.line(img, fpx(*a), fpx(*b), colour, max(1, round(width * FIELD_SCALE)))
    for spot in field.NEUTRAL_SPOTS:
        cv2.circle(img, fpx(*spot), 3, (20, 20, 20), -1)
    return img


def field_jpeg(drive, guard):
    """Top view of the field, attack goal at the top: where the robot thinks it, the ball and the other robots are,
    and where it wants to go."""
    img = empty_field()
    half, back = field.GOAL_W / 2, field.GOAL_BACK_Y
    cv2.rectangle(img, fpx(-half, back), fpx(half, field.ATTACK_GOAL_Y), GOAL_BGR[drive.attack], -1)
    cv2.rectangle(img, fpx(-half, field.OWN_GOAL_Y), fpx(half, -back), GOAL_BGR[other_goal(drive.attack)], -1)

    def arrow(start, way, colour, thick=2):
        cv2.arrowedLine(img, fpx(*start), fpx(start[0] + way[0], start[1] + way[1]), colour, thick, cv2.LINE_AA,
                        tipLength=0.2)

    def robot(at, colour, name):
        cv2.circle(img, fpx(*at), int(cfg.ROBOT_RADIUS * FIELD_SCALE), colour, 2, cv2.LINE_AA)
        label(img, name, fpx(at[0] + 7, at[1] + 7), colour)

    pose, w, brain = drive.loc.get(), drive.world, guard.brain
    for x, y in drive.loc.particles()[::3]:
        cv2.circle(img, fpx(x, y), 1, (150, 150, 150), -1)
    if not pose.confident:
        label(img, "LOST: does not know where it is", (4, 24), (0, 200, 255))
    if pose.confident or pose.std < 100:
        me = (pose.x, pose.y)
        for o in w.opponents:
            robot(o, OPPONENT_BGR, "opp")
        if w.mate_pos is not None:
            robot(w.mate_pos, MATE_BGR, "mate")
        action = getattr(brain, "action", None)
        if action is not None and getattr(brain, "desired_pos", None) is not None:
            arrow(me, brain.desired_pos, TARGET_BGR)
            arrow(me, rotate((0, 32), action.facing), HEADING_BGR, 1)
        robot(me, (0, 255, 0) if pose.confident else (0, 200, 255), "me")
        arrow(me, rotate((0, 20), drive.imu.compass() + pose.dh), (0, 255, 0))
        if w.ball_field is not None:
            cv2.circle(img, fpx(*w.ball_field), 6, BALL_BGR, -1 if w.ball_source == "cam" else 2, cv2.LINE_AA)
            if math.hypot(*w.ball_vel) > 10:
                arrow(w.ball_field, (w.ball_vel[0] * 0.3, w.ball_vel[1] * 0.3), BALL_BGR)
    return jpeg(img)


# ======== 5. The numbers under the pictures

def brain_state(drive, guard):
    w, pose, brain = drive.world, drive.loc.get(), guard.brain
    action, target = getattr(brain, "action", None), getattr(brain, "desired_pos", None)
    line = getattr(brain, "line", None)

    def r1(point):
        return None if point is None else [round(float(a), 1) for a in point]
    return {
        "attack": drive.attack,
        "state": brain.strategy.state,
        "possession": getattr(brain.strategy, "possession", None),
        "kick": drive.intent_kick,
        "dribbler": None if action is None else bool(action.dribbler),
        "target_cm": r1(target),
        "face_deg": None if action is None else round(math.degrees(action.facing), 1),
        "pose": {"x": round(pose.x, 1), "y": round(pose.y, 1), "std": round(pose.std, 1),
                 "confident": pose.confident},
        "ball": r1(w.ball_field),
        "ball_source": w.ball_source,
        "ball_speed": round(math.hypot(*w.ball_vel)),
        "has_ball": w.ball_in_capture,
        "goals": w.goal_source,
        "robots_seen": len(w.obstacles),
        "opponents": len(w.opponents),
        "line": line.source if line is not None and line.on_line else None,
        "blind": brain.status.startswith("camera blind"),
        "tick_errors": guard.errors,
        "last_error": drive.last_error if guard.in_row else None,
    }


# ======== 6. Settings

# the settings from robot_config.py that are shown too. The others are wiring, or are only read at the start
CONFIG_SETTINGS = ("TURN_MAX", "TURN_FULL_ERR", "DRIBBLE_TURN_MAX", "DRIBBLE_SPEED_MIN", "DRIBBLE_MAX_ACCEL")


class Setting:
    """One line NAME = value of a strategy file, where value works out to a number or to True/False."""

    def __init__(self, module, node, group, comment):
        self.module, self.name, self.line = module, node.targets[0].id, node.lineno
        self.file = os.path.basename(module.__file__)
        self.group, self.comment = group, comment
        self.code = compile(ast.Expression(node.value), module.__file__, "eval")
        names = [n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(node.value)
                 if isinstance(n, (ast.Name, ast.Attribute))]
        self.uses = set(names)                      # other settings that this one is worked out from
        self.degrees = getattr(getattr(node.value, "func", None), "attr", "") == "radians"    # math.radians(70)
        self.key = f"{module.__name__}.{self.name}"
        self.default = self.from_file()
        self.changed = False                        # True = changed on the page
        self.fixed = False                          # True = the code only reads it at the start

    def from_file(self):
        """The value that the line in the file gives now (it can use other settings that were changed)."""
        return eval(self.code, vars(self.module))

    @property
    def value(self):
        return getattr(self.module, self.name)

    def limits(self):
        """How far the page may change it: wide, but not so far that one loop takes minutes."""
        if isinstance(self.default, int):
            return 0, max(10, 10 * abs(self.default))
        most = 10 * abs(self.default) or 1000.0
        return (self.default / 10 if "STEP" in self.name else -most), most

    def for_page(self):
        def shown(value):
            return round(math.degrees(value), 3) if self.degrees else value
        low, high = (shown(v) for v in self.limits())
        return {"key": self.key, "name": self.name, "group": self.group, "file": self.file,
                "line": self.line, "comment": self.comment, "value": shown(self.value), "default": shown(self.default),
                "low": low, "high": high, "degrees": self.degrees, "whole": type(self.default) is int,
                "changed": self.changed, "fixed": self.fixed}


def read_settings(module, only=None):
    """All settings of a file, in the order of the file. The headings "# ======== 1. Goalie" and "# ---- shooting" and
    the comments of the file become the headings and the explanations on the page."""
    with open(module.__file__, encoding="utf-8") as f:
        text = f.read()
    lines, tree = text.splitlines(), ast.parse(text)
    found = []
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if not name.isupper() or type(getattr(module, name, None)) not in (int, float, bool):
            continue
        if name == "R":             # the size of the robot is not something to tune
            continue
        if only is None or name in only:
            found.append(Setting(module, node, heading_above(lines, node.lineno), comment_of(lines, node)))
    fixed = read_at_start(tree)
    for setting in found:
        setting.fixed = setting.name in fixed
    return found


def heading_above(lines, number):
    """The nearest headings above a line: "Goalie: blocking a shot"."""
    group = ""
    for line in reversed(lines[:number - 1]):
        if line.startswith("# ----") and not group:
            group = line.strip("# -")
        elif line.startswith("# ===="):
            section = re.sub(r"^\d+\.\s*", "", line.strip("# ="))
            group = f"{section}: {group}" if group else section
            break
    return re.sub(r"\s*\([^)]*\)", "", group)       # without the parts in brackets: they are for readers of the code


def comment_of(lines, node):
    """The comment behind a setting, also when it goes on in the lines below."""
    number = node.end_lineno
    comment = lines[number - 1][node.end_col_offset:].strip().lstrip("# ")
    while number < len(lines) and re.match(r"\s{8,}#", lines[number]):
        comment += " " + lines[number].strip("# ")
        number += 1
    return comment


def read_at_start(tree):
    """Names used for default values of functions or in the body of a class: Python reads those only once."""
    once = [d for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.Lambda))
            for d in f.args.defaults + f.args.kw_defaults if d is not None]
    once += [s for c in ast.walk(tree) if isinstance(c, ast.ClassDef)
             for s in c.body if isinstance(s, (ast.Assign, ast.AnnAssign))]
    return {n.id for part in once for n in ast.walk(part) if isinstance(n, ast.Name)}


class Settings:
    """The settings of the strategy that is playing. Changes are only in memory: they are gone after a restart."""

    def __init__(self, strategy, role):
        main = sys.modules[type(strategy).__module__]
        modules = [main] + [m for name, m in list(sys.modules.items()) if re.match(r"strategy(_|$)", name)
                            and name != "strategy_nodribbler"]
        self.modules = list({id(m): m for m in modules}.values())   # with --int "strategy" is strategy_int
        found = [s for m in self.modules for s in read_settings(m)] + read_settings(cfg, CONFIG_SETTINGS)
        other = "goalie" if role == "attack" else "striker"
        found.sort(key=lambda s: other in s.group.lower())          # the other robot's settings last
        self.by_key = {s.key: s for s in found}
        self.lock = threading.Lock()

    def for_page(self):
        return [s.for_page() for s in self.by_key.values()]

    def change(self, key, value):
        """Changes one setting. value = None: back to what the file says."""
        with self.lock:
            setting = self.by_key[key]
            if setting.fixed:
                raise ValueError(f"{setting.name} is only read when the program starts: change it in the file")
            if value is None:
                setting.changed = False
                self._write(setting, setting.from_file())
                return
            if isinstance(setting.default, bool):
                value = bool(value)
            else:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError("not a number")
                value = clamp(math.radians(value) if setting.degrees else value, *setting.limits())
                if isinstance(setting.default, int):
                    value = round(value)
            setting.changed = True
            self._write(setting, value)

    def reset(self):
        for setting in self.by_key.values():
            if setting.changed:
                self.change(setting.key, None)

    def _write(self, setting, value):
        """Sets it in its own file and in the files that import it, then in the settings worked out from it."""
        if value == setting.value:
            return
        own = {s.module for s in self.by_key.values() if s.name == setting.name}
        for module in [setting.module] + [m for m in self.modules if m not in own and hasattr(m, setting.name)]:
            setattr(module, setting.name, value)
        for other in self.by_key.values():
            if setting.name in other.uses and not other.changed:
                self._write(other, other.from_file())


# ======== 7. The commands from the page

DRIVE_OFFSETS = (0, -90, 90, 180)     # degrees the autonomous drive direction can be turned from the page


def number(data, key, low, high):
    """The number data[key], limited to low..high. The page is not trusted to send sensible values."""
    value = float(data.get(key, 0))
    if not math.isfinite(value):
        raise ValueError(f"{key} is not a number")
    return max(low, min(high, value))


def wheel_targets(cmd):
    """The four wheel speeds for one command from the page. Robot frame: x = right, y = forward, rot = turn left."""
    speed = number(cmd, "speed", 0.0, MAX_SPEED) * cfg.BASE_SPEED
    one_wheel = cmd.get("wheel")
    if one_wheel in (0, 1, 2, 3):       # spin a single wheel, to check the wiring order and direction
        speeds = [0, 0, 0, 0]
        speeds[one_wheel] = int(speed)
        return tuple(speeds)

    x, y = number(cmd, "x", -1.0, 1.0), number(cmd, "y", -1.0, 1.0)
    drive = wheel_speeds(x, y, speed * min(1.0, math.hypot(x, y)))
    rot = cfg.BASE_SPEED * number(cmd, "turn", 0.0, 1.0) * number(cmd, "rot", -1.0, 1.0)
    speeds = [w - rot for w in drive]   # same mixing and limit as motion.Mover.step
    biggest = max(abs(s) for s in speeds)
    if biggest > cfg.MOTOR_MAX:
        speeds = [s * cfg.MOTOR_MAX / biggest for s in speeds]
    return tuple(int(s) for s in speeds)


def apply_command(cmd):
    global last_command
    if drive is not None:
        if cmd.get("attack") in ("yellow", "blue") and cmd["attack"] != drive.attack:
            drive.attack = cmd["attack"]
            drive.loc.relocalise()
        drive.speed_limit = number(cmd, "auto_limit", 0.05, 1.0)
        if cmd.get("drive_offset") in DRIVE_OFFSETS:
            cfg.DRIVE_ANGLE_OFFSET = float(cmd["drive_offset"])
        drive.watched = cmd.get("tab") == "strategy"
        drive.set_auto(drive.watched and bool(cmd.get("auto")))
        drive.stop_if_stuck()
        if drive.auto or drive.turn_on:
            last_command = time.monotonic()
            return
    speeds = wheel_targets(cmd)
    dribbler_speed = number(cmd, "dribbler_speed", -MAX_DRIBBLER, MAX_DRIBBLER)
    motors.set(speeds)
    motors.dribbler_on_speed = int(dribbler_speed)
    motors.set_dribbler(bool(cmd.get("dribbler")) and motors.has_dribbler)
    last_command = time.monotonic()


def kick(cmd):
    if kicker is None:
        return {"kicked": False, "why": "this robot has no kicker (HAS_KICKER is False)"}
    kicker.pulse = number(cmd, "pulse", 0.0, MAX_KICK_PULSE)
    if kicker.kick():
        return {"kicked": True, "why": f"pulse {kicker.pulse} s"}
    return {"kicked": False, "why": "still cooling down"}


def state():
    return {
        "wheels": motors.speeds,
        "dribbler": motors.dribbler_speed,
        "compass": None if imu is None else round(math.degrees(imu.compass()), 1),
        "kick_ready": kicker is not None and kicker.ready(),
        "camera_fps": None if camera is None else round(camera.fps, 1),
        "auto": drive is not None and (drive.auto or drive.turn_on),
        "brain": None if drive is None else brain_state(drive, guard),
    }


# ======== 8. The web server

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith(("/camera.jpg", "/field.jpg")):
            if self.path.startswith("/camera"):
                picture = camera_jpeg(camera, drive, guard)
            else:
                picture = None if drive is None else field_jpeg(drive, guard)
            if picture is None:
                return self.reply(503, "text/plain", b"no picture yet")
            return self.reply(200, "image/jpeg", picture)
        if self.path == "/settings" and settings is not None:
            return self.reply(200, "application/json", json.dumps(settings.for_page()).encode())
        if "__DEFAULTS__" in PAGE:          # main() is still starting the hardware
            return self.reply(200, "text/html; charset=utf-8", STARTING_PAGE.encode())
        self.reply(200, "text/html; charset=utf-8", PAGE.encode())

    def do_POST(self):
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            cmd = json.loads(body or b"{}")
            if self.path == "/cmd":
                apply_command(cmd)
                answer = state()
            elif self.path == "/kick":
                answer = kick(cmd)
            elif self.path in ("/zero", "/relocalise") and drive is not None:
                if self.path == "/zero":
                    drive.imu.zero()
                drive.loc.relocalise()
                answer = {"ok": True}
            elif self.path == "/setting" and settings is not None:
                settings.change(cmd["key"], cmd["value"])
                answer = settings.for_page()
            elif self.path == "/settings_back" and settings is not None:
                settings.reset()
                answer = settings.for_page()
            else:
                return self.reply(404, "text/plain", b"not found")
        except (ValueError, TypeError, AttributeError, KeyError) as e:
            return self.reply(400, "text/plain", f"bad command: {e}".encode())
        self.reply(200, "application/json", json.dumps(answer).encode())

    def reply(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")     # the browser never shows an old copy of the page
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):       # the page sends 10 commands a second: do not print each one
        pass


# ======== 9. Starting and stopping

def problem(text):
    """A part that did not start: printed here and listed at the top of the page."""
    print(text)
    problems.append(text)


def start_hardware(role):
    """Starts each part on its own, so a missing camera, dribbler or other part only takes that part away."""
    global motors, ir_pcb, kicker, imu, camera, drive, guard, settings
    if role is None:
        motors, kicker, camera = FakeMotors(), FakeKicker(), FakeCamera()
        return {"dribbler_speed": FakeMotors.dribbler_on_speed, "kick_pulse": FakeKicker.pulse}

    hw = cfg.AttackRobot if role == "attack" else cfg.DefenseRobot
    try:
        from hardware import MotorThread
        try:
            motors = MotorThread(hw.DRIVE_MOTORS, hw.DRIBBLER, hw.DRIBBLER_SPEED)
        except Exception as e:
            if hw.DRIBBLER is None:
                raise
            problem(f"No dribbler (its motor driver did not answer: {e!r}). Trying the wheels without it.")
            motors = MotorThread(hw.DRIVE_MOTORS, None, 0)
        motors.start()
    except Exception as e:
        problem(f"No wheels (motor drivers did not start: {e!r})")
        motors = FakeMotors()
        motors.has_dribbler = False
    try:
        from hardware import IRPCBThread, make_kicker
        ir_pcb = IRPCBThread()
        ir_pcb.start()
        kicker = make_kicker(hw, ir_pcb)
    except Exception as e:
        problem(f"No IR PCB and no kicker (it did not start: {e!r})")
    try:
        from hardware import IMUThread
        imu = IMUThread()
        imu.start()
    except Exception as e:
        problem(f"No compass (IMU did not start: {e!r})")
    try:
        from vision import VisionThread
        compass = imu.compass if imu is not None else (lambda: 0.0)
        camera = VisionThread(compass, keep_frames=True)    # keep_frames: it keeps the newest picture for us
        camera.start()
    except Exception as e:
        camera = None
        problem(f"No camera view (camera did not start: {e!r})")
    if camera is not None and imu is not None:
        try:
            drive = DriveBot(hw, motors, ir_pcb, kicker, imu, camera)
            if role == "attack":
                from main_attack import StrikerBrain as brain_cls
            else:
                from main_defence import GoalieBrain as brain_cls
            guard = TickGuard(brain_cls(drive), drive.log)
            settings = Settings(guard.brain.strategy, role)
        except Exception as e:
            problem(f"No strategy (could not start it: {e!r})")
            drive = guard = settings = None
    else:
        problem("No strategy: it needs the camera and the IMU")
    return {"dribbler_speed": hw.DRIBBLER_SPEED if motors.has_dribbler else 0, "kick_pulse": hw.KICK_PULSE}


def stop_hardware():
    if motors is None:                  # Ctrl+C before the hardware finished starting
        return
    motors.stop()
    time.sleep(0.05)                    # lets the motor thread send the stop
    for driver in motors.drivers:
        driver.clear_faults()
    motors.running = False
    if drive is not None:
        drive.stop_threads()
    if imu is not None:
        imu.running = False
    if ir_pcb is not None:
        ir_pcb.running = False
    if camera is not None:
        camera.stop()
        camera.close()


def main():
    global PAGE
    parser = argparse.ArgumentParser(description="Drive the robot by hand, or watch and tune its strategy.")
    parser.add_argument("role", nargs="?", choices=["attack", "defense"], help="which robot this is")
    parser.add_argument("--fake", action="store_true", help="no robot: just try the page")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from other computers")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--int", action="store_true", help="international field and strategy (strategy_int.py)")
    args = parser.parse_args()
    if args.fake == (args.role is not None):
        parser.error("give attack or defense, or --fake")

    # the page server starts first, so the page loads (with a "starting" note) even while a part is slow to start
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Open http://localhost:{args.port}   (Ctrl+C here to quit)")
    try:
        defaults = start_hardware(None if args.fake else args.role)
        defaults["camera"] = camera is not None
        defaults["auto"] = drive is not None
        defaults["problems"] = problems
        defaults["dribbler"] = motors.has_dribbler
        defaults["base_speed"] = cfg.BASE_SPEED
        defaults["turn_max"] = cfg.TURN_MAX
        defaults["max_speed"] = MAX_SPEED
        defaults["max_kick_pulse"] = MAX_KICK_PULSE
        defaults["drive_offset"] = cfg.DRIVE_ANGLE_OFFSET
        PAGE = PAGE.replace("__DEFAULTS__", json.dumps(defaults))
        print("Hardware started" + (f", {len(problems)} part(s) missing (listed above)" if problems else ""))
        next_loop = time.monotonic()
        while True:
            next_loop = keep_rate(next_loop)
            if time.monotonic() - last_command > STOP_AFTER:
                if drive is not None:
                    drive.set_auto(False)
                motors.stop()
            if drive is not None:
                drive.step(guard)
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        server.shutdown()
        stop_hardware()


# ======== 10. The page (HTML and JavaScript)

STARTING_PAGE = """<!doctype html>
<meta charset="utf-8"><meta http-equiv="refresh" content="1">
<title>Robot test drive</title>
<body style="font-family: sans-serif; background: #14171c; color: #e8eaed; padding: 16px">
Starting the robot's parts... this page reloads by itself. If it stays here, look at the terminal.
</body>
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot test drive</title>
<style>
  body { font-family: sans-serif; margin: 0 auto; padding: 16px; background: #14171c; color: #e8eaed; }
  [hidden] { display: none !important; }
  #driveTab { max-width: 760px; margin: 0 auto; }
  nav { display: flex; gap: 8px; margin-bottom: 12px; }
  nav button { flex: 1; font-weight: bold; }
  fieldset { border: 1px solid #3a4150; border-radius: 8px; margin: 0 0 12px; padding: 12px; }
  legend { padding: 0 6px; color: #9fb4d0; }
  label { display: block; margin: 8px 0; }
  input[type=range] { width: 100%; }
  input[type=number] { width: 150px; font-size: 16px; background: #222833; color: inherit; border: 1px solid #3a4150;
                       border-radius: 6px; padding: 6px; }
  button { font-size: 16px; padding: 14px 0; border-radius: 8px; border: 1px solid #3a4150; background: #222833;
           color: inherit; touch-action: none; user-select: none; cursor: pointer; }
  button.on, button:active { background: #2f6fdf; }
  #pad { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  #wheels { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  #stop { width: 100%; background: #b3261e; font-weight: bold; margin-bottom: 12px; }
  #kick { width: 100%; }
  select { font-size: 16px; background: #222833; color: inherit; border: 1px solid #3a4150; border-radius: 6px; padding: 6px; }
  #status { font-family: monospace; white-space: pre-wrap; }
  .hint { color: #9aa3b2; font-size: 14px; }
  .bad { color: #ff8a80; }
  #problems { margin-bottom: 12px; }

  #strategyTab { max-width: 1900px; margin: 0 auto; }
  #views { display: grid; grid-template-columns: 3fr 2fr; gap: 12px; align-items: start; }
  #views img { display: block; width: 100%; max-height: 62vh; object-fit: contain; }
  @media (max-width: 700px) { #views { grid-template-columns: 1fr; } }
  @media (min-width: 1100px) {      /* wide screen: the settings stand next to the pictures and scroll on their own */
    #columns { display: grid; grid-template-columns: 3fr 2fr; gap: 12px; align-items: start; }
    #settingsBox { max-height: 88vh; overflow-y: auto; }
  }
  #auto { width: 100%; font-weight: bold; }
  #auto.on { background: #b3261e; }
  #autoRow { display: flex; flex-wrap: wrap; gap: 8px 20px; align-items: center; }
  #autoRow button { padding: 8px 12px; }
  #state { font-size: 22px; font-weight: bold; }
  .mono { font-family: monospace; white-space: pre-wrap; }
  .key { display: inline-block; margin-right: 14px; white-space: nowrap; }
  .key i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
  #search { width: 100%; box-sizing: border-box; font-size: 16px; padding: 8px; background: #222833; color: inherit;
            border: 1px solid #3a4150; border-radius: 6px; }
  details { border-top: 1px solid #3a4150; }
  summary { padding: 10px 0; cursor: pointer; color: #9fb4d0; }
  .setting { display: grid; grid-template-columns: minmax(150px, 1fr) minmax(80px, 160px) 90px 30px 56px; gap: 4px 12px;
             align-items: center; padding: 8px; border-radius: 6px; }
  .setting.changed { background: #26344d; }
  .setting input[type=number] { width: 100%; box-sizing: border-box; }
  .setting button { padding: 6px 0; font-size: 14px; }
  .setting .name { font-family: monospace; overflow-wrap: anywhere; }
  .setting .hint { grid-column: 1 / -1; }
  @media (max-width: 700px) { .setting { grid-template-columns: 1fr 100px 40px 70px; }
                              .setting input[type=range] { display: none; } }
  #changes { width: 100%; box-sizing: border-box; font-family: monospace; background: #222833; color: inherit;
             border: 1px solid #3a4150; border-radius: 6px; }
</style>
</head>
<body>
<nav role="tablist">
  <button id="tab-drive" role="tab" aria-controls="driveTab">Human control</button>
  <button id="tab-strategy" role="tab" aria-controls="strategyTab">Strategy</button>
</nav>
<div id="problems" class="bad" hidden></div>
<button id="stop">STOP (Space)</button>
<div id="lost" class="bad" hidden></div>

<div id="driveTab" role="tabpanel">
<fieldset>
  <legend>Move and turn (hold a button or key)</legend>
  <div id="pad">
    <button data-key="q">Q<br>turn left</button>
    <button data-key="w">W<br>forward</button>
    <button data-key="e">E<br>turn right</button>
    <button data-key="a">A<br>left</button>
    <button data-key="s">S<br>back</button>
    <button data-key="d">D<br>right</button>
  </div>
  <label>Drive speed: <b id="speedText"></b>
    <input id="speed" type="range" min="0" step="1" value="30"></label>
  <label>Turn speed: <b id="turnText"></b>
    <input id="turn" type="range" min="0" max="100" step="1"></label>
</fieldset>

<fieldset>
  <legend>Single wheel (hold) - checks the motor order and direction</legend>
  <div id="wheels">
    <button data-key="1">Wheel 1</button>
    <button data-key="2">Wheel 2</button>
    <button data-key="3">Wheel 3</button>
    <button data-key="4">Wheel 4</button>
  </div>
  <p class="hint">Uses the drive speed above. Order = DRIVE_MOTORS in robot_config.py.</p>
</fieldset>

<fieldset>
  <legend>Dribbler</legend>
  <button id="dribbler" style="width:100%">Dribbler is OFF (R)</button>
  <label>DRIBBLER_SPEED (a minus sign spins it the other way)
    <input id="dribblerSpeed" type="number" step="10000000"></label>
</fieldset>

<fieldset>
  <legend>Kicker</legend>
  <button id="kick">KICK (K)</button>
  <label>KICK_PULSE in seconds (most allowed: <span id="maxPulse"></span>)
    <input id="pulse" type="number" step="0.005" min="0"></label>
  <div id="kickText" class="hint"></div>
</fieldset>

<fieldset>
  <legend>Robot</legend>
  <div id="status">connecting...</div>
</fieldset>
</div>

<div id="strategyTab" role="tabpanel" hidden>

<fieldset id="autoBox">
  <legend>Autonomous (the robot's own strategy drives)</legend>
  <button id="auto">Autonomous is OFF (T)</button>
  <div id="autoRow">
    <label>Attack goal <select id="attack"><option>yellow</option><option>blue</option></select></label>
    <label>Speed limit <b id="limitText"></b>
      <input id="limit" type="range" min="5" max="100" step="5" value="50"></label>
    <label>Drive direction turn <select id="driveOffset"><option value="0">0 (none)</option>
      <option value="-90">90 clockwise</option><option value="90">90 anticlockwise</option>
      <option value="180">180</option></select></label>
    <button id="zero">Zero heading (facing attack goal)</button>
    <button id="reloc">Relocalise</button>
  </div>
  <p class="hint">Point the robot at the attack goal before you switch it on. STOP, Space, the other tab, another
  window or closing the page switches it off. While it is off you can still drive with W A S D Q E, at the speeds of the
  other tab, and see what the strategy would do.</p>
</fieldset>

<div id="columns">
<div>
<div id="views">
  <fieldset id="cameraBox"><legend>Camera: what it sees and where it thinks things are</legend>
    <img id="camera" alt="camera view with the detections drawn on it"></fieldset>
  <fieldset id="fieldBox"><legend>Field from above (attack goal at the top)</legend>
    <img id="field" alt="top view of the field: where the robot thinks everything is"></fieldset>
</div>
<p class="hint">
  <span class="key"><i style="background:#00ff00"></i>me, and the way I face</span>
  <span class="key"><i style="background:#00ffff"></i>where it wants to go</span>
  <span class="key"><i style="background:#78ff78"></i>thin: the way it wants to face</span>
  <span class="key"><i style="background:#ff8c00"></i>ball</span>
  <span class="key"><i style="background:#ff0000"></i>opponent</span>
  <span class="key"><i style="background:#ffffff"></i>teammate</span>
  <span class="key"><i style="background:#ff00ff"></i>white line seen</span>
  <span class="key"><i style="background:#c850ff"></i>escaping a line</span>
  <span class="key"><i style="background:#969696"></i>dots: guesses of its position</span><br>
  Camera: thick = seen now, thin = remembered or worked out from the position, "&gt;" = further than the camera sees.
</p>
<fieldset id="brainBox">
  <legend>What it is doing</legend>
  <div id="state">-</div>
  <div id="brain" class="mono"></div>
  <div id="brainError" class="mono bad"></div>
</fieldset>
</div>

<fieldset id="settingsBox">
  <legend>Strategy settings (work at once, also while it drives)</legend>
  <div id="changesBox" hidden>
    <label for="changes">Changed. Nothing is saved: copy these lines into the files, or they are gone after a restart.</label>
    <textarea id="changes" rows="3" readonly></textarea>
    <button id="resetAll" style="padding: 8px 12px">Set all back</button>
  </div>
  <div id="settingText" class="bad"></div>
  <label>Find a setting <input id="search" type="search" placeholder="name or word, for example: guard"></label>
  <div id="settings"></div>
</fieldset>
</div>
</div>

<script>
const D = __DEFAULTS__;
const $ = id => document.getElementById(id);
const held = new Set();          // keys and buttons held down right now
let dribblerOn = false;
let autoOn = false;
let tab = "drive";               // the tab that is open: "drive" or "strategy"

$("speed").max = D.max_speed * 100;
$("turn").value = D.turn_max * 100;
$("dribblerSpeed").value = D.dribbler_speed;
$("pulse").value = D.kick_pulse;
$("pulse").max = D.max_kick_pulse;
$("maxPulse").textContent = D.max_kick_pulse;

function showSliders() {
  const speed = $("speed").value / 100, turn = $("turn").value / 100;
  $("speedText").textContent = speed.toFixed(2) + " x BASE_SPEED = " + Math.round(speed * D.base_speed);
  $("turnText").textContent = "TURN_MAX " + turn.toFixed(2);
}
$("speed").oninput = $("turn").oninput = showSliders;
showSliders();

function showHeld() {
  document.querySelectorAll("button[data-key]").forEach(b => b.classList.toggle("on", held.has(b.dataset.key)));
  $("dribbler").classList.toggle("on", dribblerOn);
  if (D.dribbler) $("dribbler").textContent = "Dribbler is " + (dribblerOn ? "ON" : "OFF") + " (R)";
  $("auto").classList.toggle("on", autoOn);
  if (D.auto) $("auto").textContent = "Autonomous is " + (autoOn ? "ON - press to stop" : "OFF") + " (T)";
}
function stopAll() { held.clear(); dribblerOn = false; autoOn = false; showHeld(); send(); }
function toggleAuto() { autoOn = !autoOn && D.auto && tab === "strategy"; held.clear(); showHeld(); send(); }

function openTab(name) {         // changing tabs always stops the robot
  tab = name;
  for (const t of ["drive", "strategy"]) {
    $(t + "Tab").hidden = t !== name;
    $("tab-" + t).classList.toggle("on", t === name);
    $("tab-" + t).setAttribute("aria-selected", t === name);
  }
  location.hash = name;          // so that reloading the page opens the same tab again
  stopAll();
}
$("tab-drive").onclick = () => openTab("drive");
$("tab-strategy").onclick = () => openTab("strategy");

document.querySelectorAll("button[data-key]").forEach(b => {
  b.onpointerdown = () => { held.add(b.dataset.key); showHeld(); };
  b.onpointerup = b.onpointerleave = b.onpointercancel = () => { held.delete(b.dataset.key); showHeld(); };
});
$("stop").onclick = stopAll;
$("dribbler").onclick = () => { dribblerOn = !dribblerOn; showHeld(); };
$("kick").onclick = kick;

document.addEventListener("keydown", e => {
  const key = e.key.toLowerCase();
  if (key === " ") { e.preventDefault(); stopAll(); }        // always stops, also while typing
  else if (["number", "search", "textarea"].includes(e.target.type) || e.ctrlKey || e.metaKey) return;  // typing
  else if (e.repeat) return;
  else if (key === "r") { dribblerOn = !dribblerOn; showHeld(); }
  else if (key === "k") kick();
  else if (key === "t") toggleAuto();
  else if ("wasdqe1234".includes(key)) { held.add(key); showHeld(); }
});
document.addEventListener("keyup", e => { held.delete(e.key.toLowerCase()); showHeld(); });
window.addEventListener("blur", stopAll);           // another window in front = keys can get stuck, so stop

const axis = (plus, minus) => (held.has(plus) ? 1 : 0) - (held.has(minus) ? 1 : 0);

async function post(path, data) {
  const r = await fetch(path, {method: "POST", body: JSON.stringify(data)});
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

async function send() {
  const wheel = ["1", "2", "3", "4"].findIndex(k => held.has(k));
  const askedAuto = autoOn;      // the answer belongs to this, not to a click that comes while we wait
  try {
    const s = await post("/cmd", {
      x: axis("d", "a"), y: axis("w", "s"), rot: axis("q", "e"),
      speed: $("speed").value / 100, turn: $("turn").value / 100,
      wheel: wheel < 0 ? null : wheel,
      dribbler: dribblerOn, dribbler_speed: Number($("dribblerSpeed").value) || 0,
      tab, auto: autoOn, attack: $("attack").value, auto_limit: $("limit").value / 100,
      drive_offset: Number($("driveOffset").value),
    });
    if (askedAuto && !s.auto) { autoOn = false; showHeld(); }
    if ((s.brain !== null) !== D.auto) location.reload();   // this page is from another run of test_drive
    if (s.brain) showBrain(s.brain);
    $("status").className = "";
    $("lost").hidden = true;
    $("status").textContent = "wheel speeds sent: " + s.wheels.join(", ") +
      "\\ndribbler speed sent: " + s.dribbler +
      "\\ncompass: " + (s.compass === null ? "no IMU" : s.compass + " deg") +
      "\\nkicker: " + (s.kick_ready ? "ready" : "not ready") +
      "\\ncamera: " + (s.camera_fps === null ? "none" : s.camera_fps + " frames per second (vision speed)");
  } catch (err) {
    $("status").className = "bad";
    $("status").textContent = $("lost").textContent = "NOT CONNECTED - the robot has stopped itself. " + err.message;
    $("lost").hidden = false;
  }
}

async function kick() {
  try {
    const k = await post("/kick", {pulse: Number($("pulse").value) || 0});
    $("kickText").textContent = (k.kicked ? "Kicked: " : "No kick: ") + k.why;
  } catch (err) { $("kickText").textContent = "No kick: " + err.message; }
}

if (D.problems.length) {
  $("problems").hidden = false;
  $("problems").innerText = "Not connected (the rest still works):\\n- " + D.problems.join("\\n- ");
}
if (!D.dribbler) { $("dribbler").disabled = true; $("dribbler").textContent = "No dribbler on this robot"; }

$("limitText").textContent = $("limit").value + "%";
$("limit").oninput = () => { $("limitText").textContent = $("limit").value + "%"; };
$("driveOffset").value = String(D.drive_offset);
$("auto").onclick = toggleAuto;
$("zero").onclick = () => post("/zero", {}).catch(() => {});
$("reloc").onclick = () => post("/relocalise", {}).catch(() => {});

function showBrain(b) {
  const f = v => v === null || v === undefined ? "-" : v;
  const cm = (v, plus, minus) => Math.abs(v) + " cm " + (v < 0 ? minus : plus);
  $("state").textContent = b.state + (b.has_ball ? " - HAS BALL" : "") + (b.kick ? " - KICK" : "");
  $("brain").textContent =
    "wants:    " + (b.target_cm ? cm(b.target_cm[0], "right", "left") + ", " + cm(b.target_cm[1], "up", "down") + " the field" : "-") +
      ", face " + f(b.face_deg) + " deg, dribbler " + (b.dribbler ? "on" : "off") +
    "\\nposition: (" + b.pose.x + ", " + b.pose.y + ") +-" + b.pose.std + " cm " + (b.pose.confident ? "ok" : "LOST") +
    "\\nball:     " + (b.ball ? "(" + b.ball.join(", ") + "), " + b.ball_speed + " cm/s" : "place unknown") +
      ", from: " + b.ball_source + ", whose: " + f(b.possession) +
    "\\ngoals:    from " + f(b.goals) + "     line: " + (b.line ? "ON, from " + b.line : "off") +
    "\\nrobots:   " + b.robots_seen + " seen, " + b.opponents + " opponents known";
  $("brainError").textContent = (b.blind ? "CAMERA BLIND: no new pictures, it stands still\\n" : "") +
    (b.tick_errors ? "Strategy crashes since the start: " + b.tick_errors + (b.last_error ? ", crashing NOW: " + b.last_error +
      "\\nDid you just change a setting? Set it back." : " (it works again)") : "");
}

// ---- pictures: load the next one a moment after each one arrives, only while this tab is open
function keepLoading(img, path) {
  const next = () => { if (tab === "strategy") img.src = path + "?" + Date.now(); else setTimeout(next, 300); };
  img.onload = () => setTimeout(next, 100);
  img.onerror = () => setTimeout(next, 1000);
  next();
}

// ---- settings
const rows = {};                 // key -> the parts of its row on the page
const nice = v => typeof v === "number" ? Number(v.toPrecision(6)) : v;

function settingRow(s) {
  const row = document.createElement("div"), isSwitch = typeof s.default === "boolean";
  row.className = "setting";
  row.innerHTML = '<span class="name"></span><input type="range"><input type="number"><span></span>' +
                  '<button>undo</button><span class="hint"></span>';
  const [name, slider, box, unit, undo, hint] = row.children;
  name.textContent = s.name;
  hint.textContent = s.comment + (s.fixed ? " (Only read at the start: change it in " + s.file + ".)" : "");
  unit.textContent = s.degrees ? "deg" : "";
  slider.setAttribute("aria-label", s.name + " slider");
  box.setAttribute("aria-label", s.name);
  if (isSwitch) box.type = "checkbox";
  else {
    const size = Math.abs(s.default) || 1, step = s.whole ? 1 : 10 ** (Math.floor(Math.log10(size)) - 1);
    const clean = v => Number(v.toPrecision(3));
    slider.min = Math.max(s.low, s.default < 0 ? clean(2 * s.default) : s.default === 0 && !s.whole ? -10 : 0);
    slider.max = Math.min(s.high, s.default > 0 ? Math.max(clean(2 * s.default), step) : s.default === 0 ? 10 : 0);
    slider.step = s.whole ? 1 : step / 10;
    box.step = step;
    box.min = s.low; box.max = s.high;
    slider.oninput = () => { box.value = slider.value; };
    slider.onchange = () => change(s.key, Number(slider.value));
  }
  if (isSwitch) slider.style.visibility = "hidden";
  box.onchange = () => { if (isSwitch) change(s.key, box.checked); else if (box.value !== "") change(s.key, Number(box.value)); };
  undo.onclick = () => change(s.key, null);
  slider.disabled = box.disabled = s.fixed;
  rows[s.key] = {row, slider, box, undo, text: (s.name + " " + s.comment + " " + s.group).toLowerCase()};
  return row;
}

function showSettings(list) {
  const lines = [];
  for (const s of list) {
    const r = rows[s.key];
    if (r.box.type === "checkbox") r.box.checked = s.value; else r.box.value = r.slider.value = nice(s.value);
    r.row.classList.toggle("changed", s.changed);
    r.undo.style.visibility = s.changed ? "visible" : "hidden";
    const inFile = v => typeof v === "boolean" ? (v ? "True" : "False") : s.degrees ? "math.radians(" + nice(v) + ")" : nice(v);
    if (s.changed) lines.push(s.file + " line " + s.line + ":  " + s.name + " = " + inFile(s.value) +
                              "    (was " + inFile(s.default) + ")");
  }
  $("changesBox").hidden = !lines.length;
  $("changes").value = lines.join("\\n");
  $("changes").rows = Math.min(10, lines.length + 1);
}

async function change(key, value) {
  try { showSettings(await post("/setting", {key, value})); $("settingText").textContent = ""; }
  catch (err) { $("settingText").textContent = "Not changed: " + err.message; }
}
$("resetAll").onclick = async () => showSettings(await post("/settings_back", {}));
$("changes").onclick = () => $("changes").select();

$("search").oninput = () => {
  const words = $("search").value.toLowerCase().split(/\\s+/).filter(w => w);
  document.querySelectorAll("#settings details").forEach(d => {
    let found = 0;
    for (const row of d.querySelectorAll(".setting")) {
      const show = words.every(w => rows[row.dataset.key].text.includes(w));
      row.hidden = !show;
      row.style.display = show ? "" : "none";
      found += show;
    }
    d.hidden = !found;
    d.open = words.length > 0 && found > 0;
  });
};

async function loadSettings() {
  const list = await (await fetch("/settings")).json(), groups = {};
  for (const s of list) {
    const title = s.group + " (" + s.file + ")";
    if (!groups[title]) {
      groups[title] = document.createElement("details");
      groups[title].innerHTML = "<summary></summary>";
      groups[title].firstChild.textContent = title;
      $("settings").append(groups[title]);
    }
    const row = settingRow(s);
    row.dataset.key = s.key;
    groups[title].append(row);
  }
  showSettings(list);
}

if (D.camera) keepLoading($("camera"), "/camera.jpg"); else $("cameraBox").hidden = true;
if (D.auto) { keepLoading($("field"), "/field.jpg"); loadSettings(); }
else {
  $("fieldBox").hidden = $("brainBox").hidden = $("settingsBox").hidden = true;
  $("auto").disabled = true;
  $("auto").textContent = D.problems.length ? "The strategy is not running (why: top of the page)"
                                            : "The strategy needs a real robot (this is --fake)";
}

openTab(location.hash === "#strategy" ? "strategy" : "drive");
setInterval(send, 100);          // also the "I am still here" signal: the robot stops 0.3 s after the last one
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
