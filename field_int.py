"""Sizes and lines of the international field, in cm. (0, 0) = centre, +y = towards the goal we attack.

It has the same names as field.py. install() makes the whole program use this file instead of field.py."""
import math
import sys

import cv2
import numpy as np

RULES = "international"     # the simulator looks at this

PLAY_W = 158.0              # the playing area, lines included: from side line to side line ...
PLAY_L = 219.0              # ... and from base line to base line
OUTER = 12.0                # from the lines to the walls
LINE_W = 2.0                # the white lines are this wide
GOAL_W = 60.0               # the goals: width ...
GOAL_DEPTH = 7.4            # ... and depth
PENALTY_W = 80.0            # the penalty areas: width ...
PENALTY_D = 25.0            # ... and depth from the goal line
PENALTY_CORNER_R = 15.0     # their front corners are round, with this radius
PENALTY_LINE_W = 2.0        # the line round them is this wide ...
PENALTY_LINE_WHITE = True   # ... and white
PUSHING_LINE = 5.0          # the black pushing line is this far inside the penalty area
BLACK_LINE_W = 0.3          # ... and this wide

NEUTRAL_END = 45.0          # the other neutral spots: this far from the base line ...
NEUTRAL_X = PENALTY_W / 2   # ... and this far from the middle
# where the referee puts the ball after it went out: the middle, and two spots in front of each goal
NEUTRAL_SPOTS = [(0.0, 0.0)] + [(sx * NEUTRAL_X, sy * (PLAY_L / 2 - NEUTRAL_END)) for sy in (1, -1) for sx in (-1, 1)]

WALL_W = PLAY_W + 2 * OUTER  # from wall to wall
WALL_L = PLAY_L + 2 * OUTER

ATTACK_GOAL_Y = PLAY_L / 2 - LINE_W  # y of the goal line of the goal we attack ...
OWN_GOAL_Y = -ATTACK_GOAL_Y  # ... and of our own goal
GOAL_BACK_Y = ATTACK_GOAL_Y + GOAL_DEPTH  # y of the back wall of the goal we attack

BALL_OUT_AT_LINE = False    # False = the ball may cross the white line. It is only out at the wall
LINE_IS_OUT = False         # False = a robot may cross the line too
WALL_GAP = 2.0              # the robots stay this far off the walls

MAP_RES = 1.0               # FieldMap: pixels per cm ...
MAP_MARGIN = 30.0           # ... and cm round the walls


def max_out(robot_radius):
    """How far a robot may drive out over the lines without touching a wall."""
    return OUTER - robot_radius - WALL_GAP


def boundary_polyline(sgn):
    """The corners of a base line. sgn: 1 = at the goal we attack, -1 = at our own goal."""
    hw, hl = PLAY_W / 2 - LINE_W / 2, PLAY_L / 2 - LINE_W / 2
    pts = [(-hw, hl), (hw, hl)]
    return [(x, sgn * y) for x, y in pts]


def penalty_polyline(sgn, inset=PENALTY_LINE_W / 2, arc_steps=8):
    """The line round a penalty area, corner by corner, with round corners. inset = this far inside its outer edge."""
    hw, r = PENALTY_W / 2 - inset, PENALTY_CORNER_R - inset
    cx, cd = PENALTY_W / 2 - PENALTY_CORNER_R, PENALTY_D - PENALTY_CORNER_R
    pts = [(-hw, 0.0), (-hw, cd)]
    for k in range(1, arc_steps + 1):
        a = math.pi - k * (math.pi / 2) / arc_steps
        pts.append((-cx + r * math.cos(a), cd + r * math.sin(a)))
    for k in range(0, arc_steps + 1):
        a = math.pi / 2 - k * (math.pi / 2) / arc_steps
        pts.append((cx + r * math.cos(a), cd + r * math.sin(a)))
    pts.append((hw, 0.0))
    return [(x, sgn * (ATTACK_GOAL_Y - dd)) for x, dd in pts]


def black_line_segments():
    """The pushing lines: the shape of the penalty area, PUSHING_LINE further in."""
    segs = []
    for sgn in (1, -1):
        pts = penalty_polyline(sgn, inset=PUSHING_LINE)
        segs += list(zip(pts[:-1], pts[1:]))
    return segs


def white_line_segments():
    """All white lines, as (start, end), in the middle of the line."""
    hw, hl = PLAY_W / 2 - LINE_W / 2, PLAY_L / 2 - LINE_W / 2
    segs = [((hw, -hl), (hw, hl)), ((-hw, hl), (-hw, -hl))]
    for sgn in (1, -1):
        pts = boundary_polyline(sgn)
        segs += list(zip(pts[:-1], pts[1:]))
    for sgn in (1, -1):
        pts = penalty_polyline(sgn)
        segs += list(zip(pts[:-1], pts[1:]))
    return segs


class FieldMap:
    """A picture of the field from above that says for every place how many cm the nearest white line is away. The
    localisation in world.py uses it."""

    def __init__(self):
        self.w = int(math.ceil((WALL_W + 2 * MAP_MARGIN) * MAP_RES))
        self.h = int(math.ceil((WALL_L + 2 * MAP_MARGIN) * MAP_RES))
        lines = np.full((self.h, self.w), 255, np.uint8)
        thick = max(1, int(round(LINE_W * MAP_RES)))
        for a, b in white_line_segments():
            cv2.line(lines, self.to_map(*a), self.to_map(*b), 0, thick)
        self.lines = 255 - lines
        self.dist = cv2.distanceTransform(lines, cv2.DIST_L2, 5).astype(np.float32) / MAP_RES

    def to_map(self, x, y):
        """From cm on the field to a pixel of the picture."""
        return (int(round((x + WALL_W / 2 + MAP_MARGIN) * MAP_RES)),
                int(round((WALL_L / 2 + MAP_MARGIN - y) * MAP_RES)))

    def lookup(self, xs, ys, clip=None):
        """The distances to the nearest white line at the places (xs, ys), at most clip."""
        mx = np.rint((xs + WALL_W / 2 + MAP_MARGIN) * MAP_RES).astype(np.int32)
        my = np.rint((WALL_L / 2 + MAP_MARGIN - ys) * MAP_RES).astype(np.int32)
        inside = (mx >= 0) & (mx < self.w) & (my >= 0) & (my < self.h)
        out = np.full(xs.shape, np.float32(clip if clip is not None else 1e3))
        out[inside] = self.dist[my[inside], mx[inside]]
        if clip is not None:
            np.minimum(out, clip, out=out)
        return out


def goal_near_point(px, py, goal_y):
    """The point of a goal line that is nearest to (px, py). goal_y = ATTACK_GOAL_Y or OWN_GOAL_Y."""
    return np.clip(px, -GOAL_W / 2, GOAL_W / 2), np.full_like(np.asarray(px, dtype=np.float64), goal_y)


def goal_seen_point(px, py, goal_y):
    """The nearest point of a goal's walls inside the goal, as the camera sees it: back wall or a side wall."""
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    gw, back = GOAL_W / 2, goal_y + math.copysign(GOAL_DEPTH, goal_y)
    lo, hi = min(goal_y, back), max(goal_y, back)
    best_x, best_y = np.clip(px, -gw, gw), np.full_like(px, back)
    best_d = (best_x - px) ** 2 + (best_y - py) ** 2
    for sx in (-gw, gw):
        sy = np.clip(py, lo, hi)
        d = (sx - px) ** 2 + (sy - py) ** 2
        closer = d < best_d
        best_x, best_y, best_d = np.where(closer, sx, best_x), np.where(closer, sy, best_y), np.where(closer, d, best_d)
    return best_x, best_y


def wall_distance(px, py, angle):
    """How far the wall is from (px, py) in the direction angle."""
    dx, dy = np.cos(angle), np.sin(angle)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 1e-9, (WALL_W / 2 - px) / dx, np.where(dx < -1e-9, (-WALL_W / 2 - px) / dx, np.inf))
        ty = np.where(dy > 1e-9, (WALL_L / 2 - py) / dy, np.where(dy < -1e-9, (-WALL_L / 2 - py) / dy, np.inf))
    return np.maximum(np.minimum(tx, ty), 0.0)


def inside_play_area(x, y, margin=0.0):
    """True when (x, y) is on the playing area, or in a goal. margin = it must be this far inside."""
    if abs(x) <= PLAY_W / 2 - margin and abs(y) <= PLAY_L / 2 - margin:
        return True
    return abs(x) <= GOAL_W / 2 - margin and abs(y) <= GOAL_BACK_Y - margin


def boundary_y(x, inset=0.0):
    """How far up the field a robot may go at this x: up to the base line, or up to the back wall in front of a goal."""
    return GOAL_BACK_Y if abs(x) <= GOAL_W / 2 - inset else PLAY_L / 2


def touches_wall(x, y, r, gap=0.0):
    """True when a robot (radius r) at (x, y) touches a wall, or comes closer to it than gap."""
    return abs(x) >= WALL_W / 2 - r - gap or abs(y) >= WALL_L / 2 - r - gap


def penalty_depth(x, y, sgn):
    """How many cm (x, y) is inside a penalty area. Negative = outside. sgn: 1 = theirs, -1 = ours."""
    ax = abs(x)
    d = ATTACK_GOAL_Y - sgn * y
    cx, cd = PENALTY_W / 2 - PENALTY_CORNER_R, PENALTY_D - PENALTY_CORNER_R
    if ax > cx and d > cd:
        return PENALTY_CORNER_R - math.hypot(ax - cx, d - cd)
    return min(PENALTY_W / 2 - ax, PENALTY_D - d)


def fully_in_penalty(x, y, r, sgn):
    """True when the whole robot is in the penalty area."""
    return penalty_depth(x, y, sgn) >= r


def partly_in_penalty(x, y, r, sgn):
    """True when any part of the robot is in the penalty area."""
    return penalty_depth(x, y, sgn) > -r


def reaches_pushing_line(x, y, r, sgn):
    """True when any part of the robot is on or past the pushing line."""
    return penalty_depth(x, y, sgn) > PUSHING_LINE - r


def install():
    """Everything that is imported after this gets this file when it does `import field`."""
    me = sys.modules[__name__]
    old = sys.modules.get("field")
    if old is not None and old is not me:
        print("field_int.install(): field.py was already imported - some modules will use the RCJA field. "
              "Call install() first.")
    sys.modules["field"] = me
    import robot_config as cfg
    cfg.MAX_OUT = max_out(cfg.ROBOT_RADIUS)
    import world
    world.IGNORE_INNER_LINES = True
    world.BOUNDARY_BAND = LINE_W + 0.5
    return me


def install_international():
    """Switches the whole program to the international field and its strategy (strategy_int.py).
    Must be called before anything imports field or strategy."""
    install()
    import strategy_int
    sys.modules["strategy"] = strategy_int
