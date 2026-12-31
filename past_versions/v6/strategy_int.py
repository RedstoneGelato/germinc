"""The same job as strategy.py, for the international field (bigger field, penalty box rules).
It has its own copies of the settings: a change in strategy.py does not reach this file."""
import math
import time

import field_int as field
field.install()
import robot_config as cfg  # noqa: E402  (after install(): it sets cfg.MAX_OUT for these walls)
import keep_away  # noqa: E402
from strategy_fallback import GoalieFallback, RoughFrame, StrikerFallback
from utils import Hysteresis

R = cfg.ROBOT_RADIUS

BOX_POKE = 6.0
BOX_KEEP_INT = 4.0
BRAKE_TIME = 0.08
BRAKE_MAX = 6.0
GOALIE_LINE_D = field.PENALTY_D - R + BOX_POKE

# ---- TUNE (cm, radians)
FIELD_MARGIN = R + 4.0
BEHIND_DIST = R + 12.0
OUT_MARGIN = -cfg.MAX_OUT
ORBIT_DIST = R + 14.0
ALIGN_TOL = 6.0
ALIGN_TOL_PER_CM = 0.2
PUSH_DIST = 25.0
DRIBBLER_RANGE = 25.0
AVOID_DIST = 2 * R + 8.0
AIM_MARGIN = 5.0
POST_MARGIN = 5.0
AIM_POINTS = 7
KICK_CLEARANCE = 8.0
LEAD_TIME_MAX = 0.6
LEAD_SPEED = 100.0
CATCH_MULTI_MIN = 0.3
CATCH_MULTI_PER_CM = 0.015
RACE_MARGIN = 15.0

GUARD_RADIUS = GOALIE_LINE_D
GUARD_BISECTOR = True
GUARD_COVER = 0.6
GUARD_D_MAX = 36.0
GUARD_LEAD = 0.1
GUARD_GAIN = 15.0
GUARD_SMOOTH = 0.3
BLOCK_SPEED = 20.0
BLOCK_TIME = 1.5
BLOCK_WIDEN = 8.0
BLOCK_GAIN = 8.0            # cm from the block point where the goalie starts slowing down
BLOCK_STAY = 5.0
DANGER_DIST = 35.0
POST_SEAL = True
SEAL_SIDE = True
SEAL_SIDE_X = field.PENALTY_W / 2 - R + BOX_POKE + 1.0
SEAL_X = field.GOAL_W / 2 + 2.0
SEAL_Y = 25.0
SEAL_OPP = 45.0
SEAL_KEEP_X = field.GOAL_W / 2 - 6.0
SEAL_POST_X = field.GOAL_W / 2 - 2.0
SEAL_GAP = 0.0
SEAL_INNER_X = field.GOAL_W / 2 - 6.0
SEAL_INNER_KEEP_X = field.GOAL_W / 2 - 10.0
GOALIE_FACE_MAX = math.radians(70)
BOX_TURN = True
BOX_TURN_BEHIND = 3.0
BOX_TURN_MIN_D = 10.0
BOX_TURN_OPP = 25.0
BOX_TURN_SPEED = 0.35
BOX_KICK_DIRS = ((0.0, 1.0), (0.7, 0.7), (1.0, 0.25))
BOX_KICK_TOL = math.radians(15)
GOALIE_CLEAR_PATH = 60.0
GOALIE_KICK_TURN = math.radians(60)
GOALIE_KICK_CLEAR = 50.0
PRESSED_GAP = 45.0
PASS_SIDE = 30.0
PASS_AHEAD = 20.0
PASS_TOL = 0.25
PUSHBACK_GAP = 6.0
PUSHBACK_ANGLE = math.radians(50)
KICK_RETURN_T = 1.0
CLEAR_SHARE = True
CLEAR_SHARE_AFTER = 0.4
CLEAR_ROLL_SPEED = 250.0
CLEAR_ROLL_DECAY = 0.8
CLEAR_MEET_SPEED = 120.0
CLEAR_MEET_MIN = GOALIE_CLEAR_PATH + 2 * R
CLEAR_MEET_SIDE = R + 6.0
CLEAR_MEET_NEAR = 40.0
CLEAR_GONE_D = R + cfg.BALL_RADIUS + 15.0   # striker's camera sees the ball this far from the goalie's clear position,
CLEAR_GONE_SPEED = 50.0                     # rolling slower than this (cm/s): no clear is coming, don't wait for one
CLEAR_SEEN_TIME = 0.3       # s: how recent the striker's own camera sighting must be
DEEP_NO_TOUCH = True
DEEP_GAP = 3.0
DEEP_OPP = 35.0
GOALIE_MAX_OUT = 12.0
PUSHBACK_REACH = 40.0
GOALIE_KICK_OUT = True
GOALIE_OUT_UP = 1.0
GOALIE_KICK_OUT_TOL = 0.4
GOALIE_OUT_CLEAR = 60.0
GOALIE_ORBIT_SPD_MIN = 0.5
CHALLENGE_DIST = 70.0       # cm from our goal centre: an opponent with the ball closer than this is tackled
TAKE_LOOSE = True           # loose ball near our goal that the goalie gets to first: go and take it instead of guarding
TAKE_ZONE = 70.0            # cm from our goal line (ball y)
TAKE_MARGIN = 15.0          # cm: the goalie must be this much closer to the ball than every opponent (and the striker)
GRAB_WALL = True            # ball the goalie can't get behind (against a wall, behind our goal line): drive straight
                            # onto it facing it with the dribbler on, then turn with it and clear
GRAB_BEHIND_OFF = 4.0       # cm the get-behind point would be outside the field: counts as can't get behind
REACH_SLACK = 2.0           # cm: ball further than R + ball radius - this from where the robot centre may go (lines,
                            # MAX_OUT) can't be touched (wedged against a wall): not taken, the goalie guards instead
KICK_OUT_TRACK = True       # in a pushing fight: keep moving onto the goal-to-ball line right behind the ball (follow it
                            # when it is slid sideways) instead of standing still while turning to kick it out
KICK_OUT_PRESS = 2.0        # cm the tracking point is pushed into the ball
GOALIE_QUICK_KICK = True    # goalie with the ball: kick as soon as the kick line misses every robot and points up the
                            # field, instead of first turning all the way to the planned clearing direction
KICK_SETTLE = 0.1           # both robots: seconds the ball must have been in the capture zone before any kick fires (the
                            # zone reaches further out than the kicker does)
GOALIE_QUICK_FY = 0.0       # the kick line must point at least this much up the field (unit vector y)
GOALIE_QUICK_PATH = 35.0    # cm of kick line that must miss every robot
GOALIE_PIVOT = True         # goalie turning with the ball: swing round a point ahead of its centre (choose_pivot, at
                            # best the ball centre so the ball stays still) instead of turning on the spot
GOALIE_PIVOT_TURN = 0.6     # turn_max while swinging round the ball centre (on the spot it is cfg.DRIBBLE_TURN_MAX)
CHALLENGE_UP = 40.0
PUSHER_DIST = 28.0
PUSHER_SPEED = 10.0
OPP_ON_BALL = 12.0
CLEAR_RETURN_Y = field.OWN_GOAL_Y + 55.0
CLEAR_AWAY_Y = field.OWN_GOAL_Y + 50.0
CLEAR_OUT_X = 15.0
CONTEST_DIST = 8.0
PUSH_MULTI = 1.0
WAIT_POS = (0.0, -22.0)
NEUTRAL_WAIT = R + 11.0
GOALIE_PUSH_UP = True       # ball in their third and they don't have it: the goalie waits behind the neutral spot a
                            # pushing call would put the ball on (furthest free spot from the ball), so it can kick it
                            # straight back up: a ball put on the spot it waited at within PUSH_TAKE_TIME is taken
PUSH_UP_Y = field.PLAY_L / 6   # ball above this y = in their third
PUSH_UP_CLEAR = 5.0         # cm: every opponent must be this much further than OPP_ON_BALL from the ball to go up
PUSH_TAKE_TIME = 3.0        # s after waiting at the push-up spot that a ball put on it is still taken
PUSH_TAKE_ON = 5.0          # cm: ball this close to the push-up spot = put on it


def unit(v):
    length = math.hypot(v[0], v[1])
    if length < 1e-9:
        return (0.0, 0.0)
    return (v[0] / length, v[1] / length)


def heading_for(d):
    return math.atan2(-d[0], d[1])


def clamp_in_field(p, margin=FIELD_MARGIN):
    half_x = field.PLAY_W / 2 - margin
    half_y = field.PLAY_L / 2 - margin
    x = min(max(p[0], -half_x), half_x)
    y = min(max(p[1], -half_y), half_y)
    return [x, y]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def seg_dist(p, a, b):
    ab = (b[0] - a[0], b[1] - a[1])
    length_squared = ab[0] ** 2 + ab[1] ** 2
    if length_squared < 1e-9:
        t = 0.0
    else:
        along = (p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]
        t = max(0.0, min(1.0, along / length_squared))
    closest = (a[0] + t * ab[0], a[1] + t * ab[1])
    return dist(p, closest), t


def obstacle_centres(me, obstacles):
    centres = []
    for edge_point, size in obstacles:
        away = unit((edge_point[0] - me[0], edge_point[1] - me[1]))
        centres.append((edge_point[0] + away[0] * R, edge_point[1] + away[1] * R))
    return centres


def best_aim(ball, centres, max_range=None):
    half = field.GOAL_W / 2 - cfg.BALL_RADIUS - AIM_MARGIN
    y = field.ATTACK_GOAL_Y
    best, best_score, best_clear = (0.0, y), -1e9, -1e9
    for i in range(AIM_POINTS):
        x = -half + 2 * half * i / (AIM_POINTS - 1)
        if max_range is not None and dist(ball, (x, y)) > max_range:
            continue
        clear = clearance(ball, (x, y), centres)
        score = min(clear, 40.0) - 0.05 * abs(x)
        if score > best_score:
            best, best_score, best_clear = (x, y), score, clear
    return best, best_clear


def clearance(a, b, centres):
    gaps = [seg_dist(c, a, b)[0] - R for c in centres]
    return min(gaps, default=100.0)


def path_blocked(a, b, centres, ignore_near=None):
    worst = None
    for c in centres:
        if ignore_near is not None and dist(c, ignore_near) < 15 + R:
            continue
        d, t = seg_dist(c, a, b)
        closest_point_is_right_here = t * dist(a, b) < 2 * R
        touching_it = dist(a, c) <= 2 * R + 2
        if closest_point_is_right_here and not touching_it:
            continue
        in_the_way = d < AVOID_DIST and 0 < t < 1
        if in_the_way and (worst is None or t < worst[1]):
            worst = (c, t)
    if worst is None:
        return None
    return worst[0]


class Avoider:
    STICK = 15.0

    def __init__(self):
        self.wp = None
        self.obstacle = None
        self.side = 1.0

    def __call__(self, robot, target, centres, ignore_near=None, back_cost=0.0):
        if path_blocked(robot, target, centres, ignore_near) is None:
            self.wp = None
            self.obstacle = None
            return target

        used = [c for c in centres if ignore_near is None or dist(c, ignore_near) >= 15 + R]
        best, best_cost = None, None
        for c in used:
            candidates = (self.beside(c, target, 1.0), self.beside(c, target, -1.0),
                          self.beside_seen(c, robot, 1.0), self.beside_seen(c, robot, -1.0))
            for wp in candidates:
                if wp is None or not field.inside_play_area(wp[0], wp[1], OUT_MARGIN):
                    continue
                if path_blocked(robot, wp, used) is not None or path_blocked(wp, target, used) is not None:
                    continue
                cost = dist(robot, wp) + dist(wp, target) + back_cost * max(0.0, robot[1] - wp[1])
                if self.wp is not None and dist(wp, self.wp) < 10:
                    cost -= self.STICK
                if best_cost is None or cost < best_cost:
                    best, best_cost = wp, cost
        if best is not None:
            self.wp = best
            return clamp_in_field(best, OUT_MARGIN)

        self.wp = None
        return self.fallback(robot, target, path_blocked(robot, target, centres, ignore_near))

    @staticmethod
    def beside(c, target, side):
        u = unit((target[0] - c[0], target[1] - c[1]))
        n = (-u[1], u[0])
        L = dist(c, target)
        need = AVOID_DIST + 3
        if L <= need + 1:
            return None
        off = min(need * L / math.sqrt(L * L - need * need), 80.0)
        return [c[0] + n[0] * side * off, c[1] + n[1] * side * off]

    @staticmethod
    def beside_seen(c, robot, side):
        u = unit((c[0] - robot[0], c[1] - robot[1]))
        off = AVOID_DIST + 3
        return [c[0] - u[1] * side * off, c[1] + u[0] * side * off]

    def fallback(self, robot, target, c):
        u = unit((target[0] - c[0], target[1] - c[1]))
        n = (-u[1], u[0])
        if self.obstacle is None or dist(c, self.obstacle) > 20:
            if (robot[0] - c[0]) * n[0] + (robot[1] - c[1]) * n[1] >= 0:
                self.side = 1.0
            else:
                self.side = -1.0
        self.obstacle = c
        wp = self.beside(c, target, self.side) or [c[0] + n[0] * self.side * (AVOID_DIST + 3),
                                                   c[1] + n[1] * self.side * (AVOID_DIST + 3)]
        if not field.inside_play_area(wp[0], wp[1], OUT_MARGIN):
            self.side = -self.side
            wp = [2 * c[0] - wp[0], 2 * c[1] - wp[1]]
        return clamp_in_field(wp, OUT_MARGIN)


def choose_push_aim(ball, goal_aim, defending=False):
    if defending:
        side = math.copysign(1.0, ball[0] or 1.0)
        candidates = [goal_aim, (side * field.PLAY_W / 2, ball[1] + 40.0), (side * field.PLAY_W / 2, ball[1])]
    else:
        candidates = [goal_aim, (ball[0] * 0.5, field.ATTACK_GOAL_Y), (0.0, field.ATTACK_GOAL_Y), (0.0, 0.0)]
    best, best_cost = goal_aim, None
    for k, a in enumerate(candidates):
        u = unit((a[0] - ball[0], a[1] - ball[1]))
        behind = (ball[0] - u[0] * BEHIND_DIST, ball[1] - u[1] * BEHIND_DIST)
        cost = 2.0 * dist(behind, clamp_in_field(behind, OUT_MARGIN)) + 8.0 * k
        if best_cost is None or cost < best_cost:
            best, best_cost = a, cost
    return best


def approach(robot, ball, aim):
    u = unit((aim[0] - ball[0], aim[1] - ball[1]))
    n = (-u[1], u[0])
    r = (robot[0] - ball[0], robot[1] - ball[1])
    along = r[0] * u[0] + r[1] * u[1]
    perp = r[0] * n[0] + r[1] * n[1]
    heading = heading_for(u)
    behind = [ball[0] - u[0] * BEHIND_DIST, ball[1] - u[1] * BEHIND_DIST]
    lined_up_tol = ALIGN_TOL + ALIGN_TOL_PER_CM * (-along)

    clips = abs(perp) > lined_up_tol and seg_dist(ball, robot, behind)[0] < R + cfg.BALL_RADIUS + 3
    if along > -R * 0.6 or clips:
        side = 1.0 if perp >= 0 else -1.0
        for s in (side, -side):
            wp = [ball[0] - u[0] * ORBIT_DIST * 0.3 + n[0] * s * ORBIT_DIST,
                  ball[1] - u[1] * ORBIT_DIST * 0.3 + n[1] * s * ORBIT_DIST]
            if field.inside_play_area(wp[0], wp[1], OUT_MARGIN):
                break
        return clamp_in_field(wp, OUT_MARGIN), heading, "orbit"
    if abs(perp) > lined_up_tol:
        return clamp_in_field(behind, OUT_MARGIN), heading, "line up"
    return [ball[0] + u[0] * PUSH_DIST, ball[1] + u[1] * PUSH_DIST], heading, "push"


def around_ball(me, target, ball):
    clear = R + cfg.BALL_RADIUS + 3
    d, t = seg_dist(ball, me, target)
    if d >= clear or t <= 0.0 or t >= 1.0 or dist(me, ball) < clear:
        return target
    u = unit((target[0] - me[0], target[1] - me[1]))
    best = None
    for side in (1.0, -1.0):
        wp = [ball[0] - u[1] * side * (clear + 3), ball[1] + u[0] * side * (clear + 3)]
        if not field.inside_play_area(wp[0], wp[1], OUT_MARGIN):
            continue
        cost = dist(me, wp) + dist(wp, target)
        if best is None or cost < best[0]:
            best = (cost, wp)
    if best is None:
        return target
    return best[1]


def deep_no_touch(me, target, ball, opponents=()):
    if not DEEP_NO_TOUCH or ball is None or any(dist(o, ball) < DEEP_OPP for o in opponents):
        return target
    if ball[1] - field.OWN_GOAL_Y >= GOALIE_LINE_D + R or abs(ball[0]) >= field.GOAL_W / 2 + R or me[1] <= ball[1]:
        return target
    clear = R + cfg.BALL_RADIUS + DEEP_GAP
    d_now = dist(me, ball)
    if d_now < clear:
        u = unit((me[0] - ball[0], me[1] - ball[1]))
        return [ball[0] + u[0] * clear, ball[1] + u[1] * clear]
    d, t = seg_dist(ball, me, target)
    if d >= clear:
        return target
    v = (target[0] - me[0], target[1] - me[1])
    lo, hi = 0.0, t
    for _ in range(12):
        mid = (lo + hi) / 2
        if dist((me[0] + v[0] * mid, me[1] + v[1] * mid), ball) >= clear:
            lo = mid
        else:
            hi = mid
    return [me[0] + v[0] * lo, me[1] + v[1] * lo]


def clear_aim(ball):
    if abs(ball[0]) > CLEAR_OUT_X:
        return (math.copysign(field.PLAY_W / 2, ball[0]), ball[1] + 60.0)
    away = unit((ball[0], ball[1] - field.OWN_GOAL_Y))
    away = unit((away[0], away[1] + 1.0))
    return (ball[0] + away[0] * 100.0, ball[1] + away[1] * 100.0)


def hits_wall(me, end):
    """A ball kicked from the robot at me toward end touches a wall before end (goalie kick checks)."""
    return field.touches_wall(end[0], end[1], cfg.BALL_RADIUS)


def settled_kick(strategy, world):
    """strategy.kick, but only once the ball has been in the capture zone for KICK_SETTLE"""
    now = time.monotonic()
    if not world.ball_in_capture:
        strategy.captured_at = None
    elif strategy.captured_at is None:
        strategy.captured_at = now
    return strategy.kick and strategy.captured_at is not None and now - strategy.captured_at >= KICK_SETTLE


def reachable(ball):
    return dist(ball, clamp_in_field(ball, OUT_MARGIN)) < R + cfg.BALL_RADIUS - REACH_SLACK


def lead_ball(me, ball, vel):
    t = min(dist(me, ball) / LEAD_SPEED, LEAD_TIME_MAX)
    return clamp_in_field([ball[0] + vel[0] * t, ball[1] + vel[1] * t], -cfg.BALL_RADIUS)


def catch_speed(me, ball):
    gap = max(0.0, dist(me, ball) - R)
    return min(1.0, CATCH_MULTI_MIN + CATCH_MULTI_PER_CM * gap)


def guard_speed(me, target):
    multi = min(1.0, max(0.1, dist(me, target) / GUARD_GAIN))
    return {"spd_multi": multi, "smooth": GUARD_SMOOTH}


def angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def contested(ball, centres):
    return any(dist(c, ball) < CONTEST_DIST + R for c in centres)


def nearest_spot(ball):
    return min(field.NEUTRAL_SPOTS, key=lambda spot: dist(spot, ball))


def shover(me, ball, centres):
    if dist(me, ball) > R + cfg.BALL_RADIUS + 6:
        return None
    to_ball = math.atan2(ball[1] - me[1], ball[0] - me[0])
    for c in centres:
        if dist(c, me) > 2 * R + PUSHBACK_GAP:
            continue
        to_it = math.atan2(c[1] - me[1], c[0] - me[0])
        same_side_as_ball = abs(angle_diff(to_it, to_ball)) < PUSHBACK_ANGLE
        not_behind_us = c[1] - me[1] > -0.3 * dist(c, me)
        if same_side_as_ball and not_behind_us:
            return c
    return None


def possession(world, mate):
    if world.ball_in_capture or (mate and mate.get("has ball")):
        return "us"
    if world.ball_field is not None and GoalieStrategy.carrier(world.ball_field, world.opponents) is not None:
        return "them"
    return None


def knock_out_aim(ball, me):
    if abs(ball[0]) < 10:
        side = math.copysign(1.0, ball[0] - me[0])
    else:
        side = math.copysign(1.0, ball[0])
    return (side * field.PLAY_W / 2, ball[1] + 2 * CHALLENGE_UP)


def kick_out_side(me, ball, centres, current=None, shover=None):
    def clear(side):
        u = unit((side, GOALIE_OUT_UP))
        kick_end = (me[0] + u[0] * GOALIE_OUT_CLEAR, me[1] + u[1] * GOALIE_OUT_CLEAR)
        return clearance(me, kick_end, centres) > 0
    if current is not None and clear(current):
        return current
    if shover is not None and abs(shover[0] - me[0]) > 2.0:
        near = -math.copysign(1.0, shover[0] - me[0])
    else:
        near = math.copysign(1.0, ball[0] or me[0] or 1.0)
    if clear(near) or not clear(-near):
        return near
    return -near


def pass_aim(me, striker, centres):
    others = [c for c in centres if dist(c, striker) > R]
    cands = []
    for side in (1.0, -1.0):
        p = clamp_in_field([striker[0] + side * PASS_SIDE, striker[1] + PASS_AHEAD])
        cands.append((clearance(me, p, others), p))
    open_ = [c for c in cands if c[0] > KICK_CLEARANCE]
    if len(open_) == 1:
        return open_[0][1]
    if open_:
        return min(open_, key=lambda c: abs(c[1][0]))[1]
    return max(cands, key=lambda c: c[0])[1]


def rel(p, pose):
    return [p[0] - pose.x, p[1] - pose.y]


COMMS_GRACE = 10.0


class MateMemory:

    def __init__(self):
        self.on_at = -1e9

    def __call__(self, mate):
        now = time.monotonic()
        if mate:
            if mate.get("bot active") == 1:
                self.on_at = now
            return mate
        if now - self.on_at < COMMS_GRACE:
            return {"bot active": 1, "command": 0}
        return mate


def push_up_spot(ball, bodies):
    """The neutral spot a pushing call puts the ball on: the free one furthest from the ball (free = no robot centre
    within R + 10 cm). Only spots in our half; None if the furthest free one is not."""
    free = [p for p in field.NEUTRAL_SPOTS if all(dist(p, b) > R + 10.0 for b in bodies)] or list(field.NEUTRAL_SPOTS)
    spot = max(free, key=lambda p: dist(p, ball))
    return spot if spot[1] < 0 else None


def mate_active(mate):
    return bool(mate) and mate.get("bot active") == 1


def box_limit(partly_ok=True):
    return R - BOX_POKE if partly_ok else -(R + BOX_KEEP_INT)


def box_out_dir(p, sgn):
    e = 0.5
    gx = field.penalty_depth(p[0] + e, p[1], sgn) - field.penalty_depth(p[0] - e, p[1], sgn)
    gy = field.penalty_depth(p[0], p[1] + e, sgn) - field.penalty_depth(p[0], p[1] - e, sgn)
    d = unit((-gx, -gy))
    return d if d != (0.0, 0.0) else (0.0, float(-sgn))


BOX_DETOUR = 10.0


def box_guard(me, target, limits, brake=0.0):
    here = {s: field.penalty_depth(me[0], me[1], s) for s in limits}

    def depth_over(p):
        over = -1e9
        for s, lim in limits.items():
            dep = field.penalty_depth(p[0], p[1], s)
            b = brake if dep > here[s] + 0.5 else 0.0
            over = max(over, dep - lim + b)
        return over

    for s, lim in limits.items():
        over = field.penalty_depth(me[0], me[1], s) - lim
        if over > 0:
            d = box_out_dir(me, s)
            return [me[0] + d[0] * (over + 8.0), me[1] + d[1] * (over + 8.0)]
    target = list(target)
    for _ in range(3):
        worst = max(limits, key=lambda s: field.penalty_depth(target[0], target[1], s) - limits[s])
        over = field.penalty_depth(target[0], target[1], worst) - limits[worst]
        if over <= 0:
            break
        d = box_out_dir(target, worst)
        target = [target[0] + d[0] * (over + 0.5), target[1] + d[1] * (over + 0.5)]
    n = int(dist(me, target))
    last = list(me)
    for i in range(1, n + 1):
        p = [me[0] + (target[0] - me[0]) * i / n, me[1] + (target[1] - me[1]) * i / n]
        if depth_over(p) > 0:
            if dist(last, me) < 2.0:
                s = max(limits, key=lambda s: field.penalty_depth(p[0], p[1], s) - limits[s])
                return [me[0], me[1] - s * BOX_DETOUR]
            return last
        last = p
    return target


class BoxGuard:
    BRAKE_WINDOW = 0.15

    def __init__(self, brake=True):
        self.brake = brake
        self.poses = []
        self.speed = 0.0

    def __call__(self, out, pose, limits):
        if pose is None or not pose.confident:
            self.poses = []
            return out
        now = time.monotonic()
        self.poses.append((now, pose.x, pose.y))
        while len(self.poses) > 2 and now - self.poses[1][0] >= self.BRAKE_WINDOW:
            self.poses.pop(0)
        t0, x0, y0 = self.poses[0]
        if now - t0 >= self.BRAKE_WINDOW * 0.5:
            self.speed = math.hypot(pose.x - x0, pose.y - y0) / (now - t0)
        move, heading, dribbler = out
        me = (pose.x, pose.y)
        unsure = max(0.0, pose.std - cfg.PRECISE_STD)
        limits = {s: lim - unsure for s, lim in limits.items()}
        brake = min(BRAKE_MAX, self.speed * BRAKE_TIME) if self.brake else 0.0
        target = box_guard(me, (me[0] + move[0], me[1] + move[1]), limits, brake)
        return rel(target, pose), heading, dribbler


class GoalieStrategy:

    def __init__(self, has_dribbler=True):
        self.has_dribbler = has_dribbler
        self.fallback = GoalieFallback()
        self.rough = RoughFrame()
        self.botstate_hyst = Hysteresis(hold_time=0.11, instant_enter=lambda v: v == 1)
        self.botstate = 0
        self.speed = {}
        self.kick = False
        self.chasing = False
        self.phase = ""
        self.possession = None
        self.out_side = None
        self.kicked_at = -1e9
        self.captured_at = None
        self.sealing = False
        self.alone = None
        self.avoid = Avoider()
        self.mate_mem = MateMemory()
        self.box_guard = BoxGuard(brake=False)
        self.clear_plan = None
        self.clear_plan_at = -1e9
        self.push_spot = None
        self.push_up_at = -1e9

    def reset(self):
        self.fallback.reset()
        self.rough.reset()
        self.botstate_hyst.reset()

    def update(self, world, compass, mate, line_touches):
        planned_at = self.clear_plan_at
        view = None if world.pose is not None and world.pose.confident else self.rough.view(world, mate)
        world = view or world
        out = self._update(world, compass, mate, line_touches)
        self.kick = settled_kick(self, world)
        if view is not None:
            self.phase = "rough " + self.phase
        if self.clear_plan is not None and self.clear_plan_at == planned_at:
            now = time.monotonic()
            if not (self.kicked_at >= self.clear_plan_at and now - self.kicked_at < CLEAR_SHARE_AFTER):
                self.clear_plan = None
        return self.box_guard(out, world.pose, {-1: box_limit(), 1: box_limit()})

    def _update(self, world, compass, mate, line_touches):
        mate = self.mate_mem(mate)
        pose = world.pose
        self.kick = False
        self.possession = possession(world, mate)

        if pose is None or not pose.confident:
            command = mate.get("command") if mate else None
            mate_on = mate.get("bot active") if mate else None
            out = self.fallback.update(world, compass, command, mate_on, line_touches)
            self.botstate = 10 + self.fallback.botstate
            self.speed = self.fallback.speed
            self.chasing = self.fallback.chasing
            self.kick = getattr(self.fallback, "kick", False)
            self.phase = "fallback"
            return out

        me = (pose.x, pose.y)
        ball = world.ball_field
        goal = (0.0, field.OWN_GOAL_Y)
        striker_on = mate_active(mate)
        self.taking = False

        if not striker_on:
            if self.alone is None:
                self.alone = StrikerStrategy()
            out = self.alone.update(world, compass, mate, line_touches)
            self.kick = self.alone.kick
            self.speed = self.alone.speed
            self.chasing = self.alone.chasing
            self.botstate = self.alone.botstate
            self.command = self.alone.command
            self.phase = "alone: " + self.alone.phase
            return out
        self.alone = None

        if ball is None:
            raw = 0
        elif world.ball_in_capture and self.has_dribbler and self.carrier(ball, world.opponents) is None:
            raw = 1
        else:
            in_box = abs(ball[0]) < field.PENALTY_W / 2 and ball[1] < field.OWN_GOAL_Y + field.PENALTY_D
            clearing = self.botstate in (1, 2)
            opp_on_ball = self.possession == "them"
            pushed_at_goal = dist(ball, goal) < PUSHER_DIST and world.ball_vel[1] < -PUSHER_SPEED
            striker_chasing_it = striker_on and mate.get("command") == 0 and mate.get("chasing")
            just_kicked = time.monotonic() - self.kicked_at <= KICK_RETURN_T
            if opp_on_ball and dist(ball, goal) < CHALLENGE_DIST:
                raw = 2
            elif self.take_loose(world, mate, me, ball):
                raw = 2
            elif opp_on_ball and not pushed_at_goal:
                raw = 3
            elif in_box and dist(me, ball) < DANGER_DIST:
                raw = 2
            elif clearing and ball[1] < CLEAR_RETURN_Y and not striker_chasing_it and not just_kicked:
                raw = 2
            else:
                raw = 3
        too_far_out = me[1] > field.OWN_GOAL_Y + field.PENALTY_D + GOALIE_MAX_OUT
        free_spot_ball = (self.push_spot is not None and ball is not None and not world.ball_in_capture
                          and time.monotonic() - self.push_up_at < PUSH_TAKE_TIME
                          and dist(ball, self.push_spot) < PUSH_TAKE_ON)
        if free_spot_ball:
            raw = 2
        if raw == 2 and too_far_out and not free_spot_ball and not self.taking:
            raw = 3
        self.botstate = self.botstate_hyst.update(raw)
        if ball is None and self.botstate != 0:
            self.botstate = 0
        self.chasing = self.botstate in (1, 2)

        centres = obstacle_centres(me, world.obstacles_field)
        self.sealing = (ball is not None and not world.ball_in_capture
                        and self.wide_threat(ball, centres, SEAL_KEEP_X if self.sealing else SEAL_X))
        if self.sealing:
            target = self.seal_spot(ball)
            face = heading_for((ball[0] - me[0], ball[1] - me[1]))
            heading = max(-GOALIE_FACE_MAX, min(GOALIE_FACE_MAX, face))
            target = around_ball(me, target, ball)
            target = deep_no_touch(me, target, ball, world.opponents)
            self.speed = {"spd_multi": 1.0, "smooth": GUARD_SMOOTH}
            self.phase = "seal post"
            return rel(target, pose), heading, False

        if ball is not None:
            sh = shover(me, ball, centres)
        else:
            sh = None
        if sh is None:
            self.out_side = None
        else:
            if GOALIE_KICK_OUT and world.ball_in_capture and self.has_dribbler:
                other_robots = [c for c in centres if c is not sh]
                self.out_side = kick_out_side(me, ball, other_robots, self.out_side, shover=sh)
                heading = heading_for((self.out_side, GOALIE_OUT_UP))
                err = abs(angle_diff(heading, compass))
                self.kick = err < GOALIE_KICK_OUT_TOL or self.quick_kick(me, compass, centres)
                self.speed = {}
                self.phase = "kick out"
                if KICK_OUT_TRACK:
                    u = unit((ball[0], ball[1] - field.OWN_GOAL_Y))
                    back = R + cfg.BALL_RADIUS - KICK_OUT_PRESS
                    self.speed = {"spd_multi": 1.0}
                    return rel([ball[0] - u[0] * back, ball[1] - u[1] * back], pose), heading, True
                return rel(list(me), pose), heading, True
            d = unit((sh[0] - me[0], sh[1] - me[1]))
            target = clamp_in_field([me[0] + d[0] * PUSHBACK_REACH, me[1] + d[1] * PUSHBACK_REACH], OUT_MARGIN)
            self.speed = {"spd_multi": 1.0}
            self.phase = "push back"
            return rel(target, pose), 0.0, False

        dribbler = False
        self.speed = {}

        block = None
        if ball is not None and self.botstate != 1 and not contested(ball, obstacle_centres(me, world.obstacles_field)):
            block = self.block_point(me, ball, world.ball_vel)
        if block is not None:
            target = block
            if abs(block[0] - me[0]) < BLOCK_STAY:
                target = [me[0], block[1]]
            face = heading_for((ball[0] - me[0], ball[1] - me[1]))
            heading = max(-GOALIE_FACE_MAX, min(GOALIE_FACE_MAX, face))
            self.phase = "block"
            self.speed = {"spd_multi": min(1.0, max(0.1, dist(me, target) / BLOCK_GAIN)), "smooth": GUARD_SMOOTH}
            return rel(target, pose), heading, False

        push_up = None
        if (GOALIE_PUSH_UP and striker_on and ball is not None and ball[1] > PUSH_UP_Y and self.botstate in (0, 3)
                and self.possession != "them"
                and all(dist(o, ball) > R + OPP_ON_BALL + PUSH_UP_CLEAR for o in world.opponents)):
            bodies = list(world.opponents) + ([mate["pos"]] if mate.get("pos") else [])
            push_up = push_up_spot(ball, bodies)
        if push_up is not None:
            self.push_spot, self.push_up_at = push_up, time.monotonic()
            target, heading = (push_up[0], push_up[1] - NEUTRAL_WAIT), 0.0
            self.phase = "push-up spot"
            self.speed = guard_speed(me, target)
        elif self.botstate == 0:
            target, heading = (0.0, goal[1] + GUARD_RADIUS), 0.0
            self.phase = "guard middle"
            self.speed = guard_speed(me, target)
        elif self.botstate == 3:
            b = (ball[0] + world.ball_vel[0] * GUARD_LEAD, ball[1] + world.ball_vel[1] * GUARD_LEAD)
            target, heading = self.guard(me, b)
            self.speed = guard_speed(me, target)
            target = deep_no_touch(me, around_ball(me, target, ball), ball, world.opponents)
            self.phase = "guard"
        else:
            centres = obstacle_centres(me, world.obstacles_field)
            aim, clear = best_aim(ball, centres)
            if self.botstate == 1:
                target, heading = self.clear_ball(world, compass, mate, me, aim, centres, striker_on)
                dribbler = True
                if CLEAR_SHARE:
                    self.clear_plan = [round(me[0]), round(me[1]), round(heading, 2)]
                    self.clear_plan_at = time.monotonic()
            else:
                target, heading, dribbler = self.take_ball(world, me, ball, aim, centres)
        return rel(target, pose), heading, dribbler

    def clear_ball(self, world, compass, mate, me, aim, centres, striker_on):
        near_box = abs(me[0]) < field.PENALTY_W / 2 + R
        if BOX_TURN and me[1] < field.OWN_GOAL_Y + field.PENALTY_D + R and near_box:
            target, heading = self.box_clear(compass, me, centres)
            self.kick = self.kick or self.quick_kick(me, compass, centres)
            return self.pivot_turn(world, me, compass, heading, target), heading
        target = list(me)
        striker = mate.get("pos") if striker_on else None
        fwd = (-math.sin(compass), math.cos(compass))
        pressed = any(dist(o, me) < 2 * R + PRESSED_GAP for o in world.opponents)
        if pressed:
            nearest = min(world.opponents, key=lambda o: dist(o, me), default=None)
            if nearest is not None and abs(nearest[0] - me[0]) > 2.0:
                side = -math.copysign(1.0, nearest[0] - me[0])
            else:
                side = math.copysign(1.0, me[0] or 1.0)

            def open_way(sd):
                u = unit((sd * 0.6, 1.0))
                return clearance(me, (me[0] + u[0] * GOALIE_CLEAR_PATH, me[1] + u[1] * GOALIE_CLEAR_PATH), centres) > 0
            if not open_way(side) and open_way(-side):
                side = -side
            heading = heading_for((side * 0.6, 1.0))
            ahead = (me[0] + fwd[0] * GOALIE_CLEAR_PATH, me[1] + fwd[1] * GOALIE_CLEAR_PATH)
            self.kick = fwd[1] > 0.3 and clearance(me, ahead, centres) > 0
            self.phase = "clear now"
        elif striker is not None and striker[1] > me[1] + R:
            p = pass_aim(me, striker, centres)
            heading = heading_for((p[0] - me[0], p[1] - me[1]))
            err = abs(angle_diff(heading, compass))
            others = [c for c in centres if dist(c, striker) > R]
            ahead = (me[0] + fwd[0] * GOALIE_CLEAR_PATH, me[1] + fwd[1] * GOALIE_CLEAR_PATH)
            self.kick = err < PASS_TOL and clearance(me, ahead, others) > 0
            self.phase = "clear pass"
        else:
            want = heading_for((aim[0] - me[0], aim[1] - me[1]))
            heading = max(-GOALIE_KICK_TURN, min(GOALIE_KICK_TURN, want))
            ahead = (me[0] + fwd[0] * GOALIE_KICK_CLEAR, me[1] + fwd[1] * GOALIE_KICK_CLEAR)
            self.kick = abs(compass) < GOALIE_KICK_TURN + 0.1 and clearance(me, ahead, centres) > 0
            self.phase = "clear kick"
        self.kick = self.kick or self.quick_kick(me, compass, centres)
        return self.pivot_turn(world, me, compass, heading, target), heading

    def pivot_turn(self, world, me, compass, heading, target):
        """Where to drive while turning from compass to heading with the ball held: on the circle round the
        choose_pivot point (the shorter way that fits), PIVOT_LEAD ahead of the robot heading; target if no swing fits
        or the turn is small."""
        error = angle_diff(heading, compass)
        if not GOALIE_PIVOT or abs(error) < PIVOT_LEAD:
            return target
        aim = (me[0] - math.sin(heading) * 100.0, me[1] + math.cos(heading) * 100.0)
        ways = [choose_pivot(me, compass, aim, world.opponents, PIVOT_DS, w) for w in (1, -1)]
        ways = [w for w in ways if w is not None and w[1]]
        if not ways:
            return target
        p, d, _, _ = min(ways, key=lambda w: w[3])
        h = compass + math.copysign(PIVOT_LEAD, error)
        self.speed = {"spd_multi": PIVOT_SPD, "turn_max": GOALIE_PIVOT_TURN if d == PIVOT_DS[0] else PIVOT_TURN_MAX}
        self.phase += " pivot"
        return [p[0] + math.sin(h) * d, p[1] - math.cos(h) * d]

    @staticmethod
    def quick_kick(me, compass, centres):
        if not GOALIE_QUICK_KICK:
            return False
        fwd = (-math.sin(compass), math.cos(compass))
        end = (me[0] + fwd[0] * GOALIE_QUICK_PATH, me[1] + fwd[1] * GOALIE_QUICK_PATH)
        return fwd[1] > GOALIE_QUICK_FY and clearance(me, end, centres) > 0

    def take_loose(self, world, mate, me, ball):
        """TAKE_LOOSE: nobody has the ball, it is within TAKE_ZONE of our goal line and the goalie gets there
        TAKE_MARGIN sooner than every opponent and the striker. Sets self.taking."""
        if (not TAKE_LOOSE or ball[1] > field.OWN_GOAL_Y + TAKE_ZONE or self.possession == "them"
                or not reachable(ball)):
            return False
        d = dist(me, ball)
        others = list(world.opponents) + ([mate["pos"]] if mate and mate.get("pos") else [])
        self.taking = all(d + TAKE_MARGIN < dist(o, ball) for o in others)
        return self.taking

    def box_clear(self, compass, me, centres):
        side = math.copysign(1.0, me[0] or 1.0)

        def path(dvec):
            u = unit(dvec)
            end = (me[0] + u[0] * GOALIE_CLEAR_PATH, me[1] + u[1] * GOALIE_CLEAR_PATH)
            if hits_wall(me, end):
                return -1.0
            return clearance(me, end, centres)
        cands = []
        for dx, dy in BOX_KICK_DIRS:
            for sd in ((side, -side) if dx else (1.0,)):
                cands.append((dx * sd, dy))
        keep = getattr(self, "box_dir", None) if self.phase == "box clear" else None
        if keep is not None and path(keep) > 0:
            best = keep
        else:
            open_ = [c for c in cands if path(c) > 0]
            best = open_[0] if open_ else max(cands, key=path)
        self.box_dir = best
        heading = heading_for(best)
        fwd = (-math.sin(compass), math.cos(compass))
        ahead = (me[0] + fwd[0] * GOALIE_CLEAR_PATH, me[1] + fwd[1] * GOALIE_CLEAR_PATH)
        self.kick = (abs(angle_diff(heading, compass)) < BOX_KICK_TOL and fwd[1] > 0.0
                     and clearance(me, ahead, centres) > 0)
        self.phase = "box clear"
        return list(me), heading

    def take_ball(self, world, me, ball, aim, centres):
        in_box = abs(ball[0]) < field.PENALTY_W / 2 + cfg.BALL_RADIUS and ball[1] < field.OWN_GOAL_Y + field.PENALTY_D
        too_deep = abs(ball[0]) < field.GOAL_W / 2 + R and ball[1] - field.OWN_GOAL_Y < BOX_TURN_MIN_D
        contested = any(dist(o, ball) < BOX_TURN_OPP for o in world.opponents)
        if BOX_TURN and in_box and ball[1] < me[1] - BOX_TURN_BEHIND and not too_deep and not contested:
            u = unit((me[0] - ball[0], me[1] - ball[1]))
            reach = R + cfg.BALL_RADIUS - 2.0
            target = [ball[0] + u[0] * reach, ball[1] + u[1] * reach]
            heading = heading_for((ball[0] - me[0], ball[1] - me[1]))
            d = dist(me, ball)
            self.speed = {"spd_multi": BOX_TURN_SPEED if d < R + 20 else catch_speed(me, ball)}
            self.phase = "box turn"
            return target, heading, True
        defending = ball[1] < CLEAR_AWAY_Y
        if self.possession == "them":
            aim, defending = knock_out_aim(ball, me), True
        elif defending:
            aim = clear_aim(ball)
        if GRAB_WALL and self.possession != "them" and not contested:
            push_aim = choose_push_aim(ball, aim, defending)
            u = unit((push_aim[0] - ball[0], push_aim[1] - ball[1]))
            behind = (ball[0] - u[0] * BEHIND_DIST, ball[1] - u[1] * BEHIND_DIST)
            if not reachable(ball):
                target, heading = self.guard(me, ball)
                self.speed = guard_speed(me, target)
                self.phase = "guard (ball stuck)"
                return deep_no_touch(me, around_ball(me, target, ball), ball, world.opponents), heading, False
            if ball[1] < field.OWN_GOAL_Y or dist(behind, clamp_in_field(behind, OUT_MARGIN)) > GRAB_BEHIND_OFF:
                v = unit((me[0] - ball[0], me[1] - ball[1]))
                reach = R + cfg.BALL_RADIUS - 2.0
                target = clamp_in_field([ball[0] + v[0] * reach, ball[1] + v[1] * reach], OUT_MARGIN)
                self.speed = {"spd_multi": catch_speed(me, ball)}
                self.phase = "grab"
                return target, heading_for((ball[0] - me[0], ball[1] - me[1])), True
        target, heading, dribbler = self.go_for_ball(me, ball, world.ball_vel, aim, centres, defending)
        if self.phase == "orbit" and ball[1] > field.OWN_GOAL_Y + R + 3:
            target, heading = self.guard(me, ball)
            self.speed = guard_speed(me, target)
            target = around_ball(me, target, ball)
            self.phase = "guard (ball behind)"
            dribbler = False
        return deep_no_touch(me, target, ball, world.opponents), heading, dribbler

    def note_kick(self):
        if self.kick:
            self.kicked_at = time.monotonic()

    @staticmethod
    def carrier(ball, opponents):
        closest = min(opponents, key=lambda o: dist(o, ball), default=None)
        if closest is not None and dist(closest, ball) < R + OPP_ON_BALL:
            return closest
        return None

    @staticmethod
    def wide_threat(ball, centres, min_x=SEAL_X):
        if not POST_SEAL or ball[1] > field.OWN_GOAL_Y + SEAL_Y:
            return False
        inner_x = SEAL_INNER_KEEP_X if min_x < SEAL_X else SEAL_INNER_X
        if abs(ball[0]) < min(min_x, inner_x):
            return False
        return any(dist(c, ball) < SEAL_OPP for c in centres)

    @staticmethod
    def seal_spot(ball):
        if SEAL_SIDE and abs(ball[0]) - 2.0 >= SEAL_SIDE_X:
            return [math.copysign(SEAL_SIDE_X, ball[0]), field.OWN_GOAL_Y + R + SEAL_GAP]
        return [math.copysign(min(SEAL_POST_X, abs(ball[0]) - 2.0), ball[0]), field.OWN_GOAL_Y + R + SEAL_GAP]

    @staticmethod
    def block_point(me, ball, vel):
        """Where to stop a ball rolling at our goal: the nearest point to the robot on the ball's line, never closer to
        the goal than y_line. None if it isn't a shot at our goal."""
        if vel[1] > -BLOCK_SPEED:
            return None
        y_line = field.OWN_GOAL_Y + GOALIE_LINE_D
        if ball[1] < y_line:
            return None
        t_goal = (field.OWN_GOAL_Y - ball[1]) / vel[1]
        x_goal = ball[0] + vel[0] * t_goal
        if t_goal > BLOCK_TIME or abs(x_goal) > field.GOAL_W / 2 + BLOCK_WIDEN:
            return None
        t_near = ((me[0] - ball[0]) * vel[0] + (me[1] - ball[1]) * vel[1]) / (vel[0] ** 2 + vel[1] ** 2)
        t = max(0.0, min(t_near, (y_line - ball[1]) / vel[1]))
        lim = field.GOAL_W / 2 + R
        return [max(-lim, min(lim, ball[0] + vel[0] * t)), ball[1] + vel[1] * t]

    @staticmethod
    def guard(me, b):
        goal = (0.0, field.OWN_GOAL_Y)
        face = heading_for((b[0] - me[0], b[1] - me[1]))
        bd = b[1] - goal[1]
        if GUARD_BISECTOR and bd > GOALIE_LINE_D + R:
            half = field.GOAL_W / 2 - cfg.BALL_RADIUS
            u1, u2 = unit((-half - b[0], -bd)), unit((half - b[0], -bd))
            u = unit((u1[0] + u2[0], u1[1] + u2[1]))
            d = max(GOALIE_LINE_D, min(GUARD_COVER * bd, GUARD_D_MAX, bd - R - 5.0))
            t = (bd - d) / max(-u[1], 1e-3)
            lim = field.PENALTY_W / 2 - R
            x = max(-lim, min(lim, b[0] + u[0] * t))
            return [x, goal[1] + d], max(-GOALIE_FACE_MAX, min(GOALIE_FACE_MAX, face))
        v = unit((b[0] - goal[0], b[1] - goal[1]))
        x = goal[0] + v[0] * GUARD_RADIUS
        y = max(goal[1] + v[1] * GUARD_RADIUS, goal[1] + R + 3)
        lim = field.PENALTY_W / 2 - R
        x = max(-lim, min(lim, x))
        face = heading_for((b[0] - me[0], b[1] - me[1]))
        return [x, y], max(-GOALIE_FACE_MAX, min(GOALIE_FACE_MAX, face))

    def go_for_ball(self, me, ball, vel, aim, centres, defending=False):
        b = lead_ball(me, ball, vel)
        target, heading, self.phase = approach(me, b, choose_push_aim(b, aim, defending))
        if self.phase != "push":
            target = around_ball(me, target, b)
        if self.phase in ("orbit", "line up"):
            self.speed = {"spd_min": GOALIE_ORBIT_SPD_MIN}
        if self.phase == "push":
            race = any(dist(c, ball) < dist(me, ball) + RACE_MARGIN for c in centres)
            self.speed = {"spd_multi": PUSH_MULTI if race else catch_speed(me, ball)}
        nav = b if self.phase == "push" else target
        wp = self.avoid(me, nav, centres, ignore_near=b)
        if wp is not nav:
            target = wp
        return target, heading, dist(me, ball) < DRIBBLER_RANGE


CHASE_EXAGGERATE = 1.7
CHASE_FACE_DIST = 55.0
CHASE_FACE_ANGLE = 60.0
FACE_BALL = True
OUR_CORNER_X = field.GOAL_W / 2 + 5.0
OUR_CORNER_Y = 45.0
TURN_AWAY_SPEED = 0.4
TURN_AWAY_DONE = math.radians(30)
TURN_AWAY_SIDE_FY = -0.3
TURN_AFTER_EDGE = True
TURN_EDGE_TIME = 0.5
FACE_BALL_SPEED = 0.5
EDGE_CAPTURE = True
EDGE_CAPTURE_RANGE = 45.0
EDGE_CAPTURE_SPEED = 0.6
EDGE_SKIP_CORNERS = True
EDGE_CORNER = 10.0
EDGE_WALL_GAP = 2.0
BALL_PAST = True            # ball past the outer line (live on this field): if reachable() the edge capture gets it even
                            # in a corner, the robot going onto the line; if not, wait behind the neutral spot nearest
                            # the ball, where the lack-of-progress call will put it
CARRY_FACING = math.radians(10)
CARRY_KICK_HOLD = 0.2
CARRY_KICK_RANGE = 70.0
QUICK_SHOT_TIME = 1.0
QUICK_SHOT_RANGE = 130.0
CHARGED_DIST = 50.0
CHARGED_SPEED = 15.0
OPEN_SHOT_RANGE = 120.0
LONG_SHOT_FROM = 70.0
LONG_SHOT_ROOM = cfg.BALL_RADIUS + 4.0
HEAD_ON_GAP = 8.0
HEAD_ON_ANGLE = math.radians(40)
SLIP_SIDE = 25.0
SLIP_FORWARD = 15.0
BOX_KEEP = R + 2.0
CARRY_FRONT_CONE = math.radians(60)
CARRY_CONTACT_RANGE = 60.0
CARRY_LEAD = 0.3
CARRY_TURN_MAX = math.radians(120)
CARRY_TURN_STEP = math.radians(10)
CARRY_CLOSING = 20.0
CORNER_REACHED = 8.0
CARRY_AIM_CORNER = True
FEINT = True
FEINT_RANGE = 120.0
FEINT_KEEPER_D = 50.0
FEINT_MID = 4.0
FEINT_AIM_IN = 10.0
FEINT_ROOM = 2.0
FEINT_SPD = 0.7
FEINT_MAX_TIME = 1.5
NO_CONTACT = True           # never drive toward an opponent partly in its own penalty area within NO_CONTACT_GAP
NO_CONTACT_GAP = 6.0        # cm between the two robots
SIDE_CARRY = True           # ball caught within SIDE_EDGE of a side line (not facing our goal): carry it up along that
                            # side line facing the side wall (the robot between the ball and the middle of the field) to
                            # their corner, then back along their base line facing the wall until the ball has a clear
                            # shot (back_shot), then swing round the ball and shoot (pivot_shot); with BANK_SHOT,
                            # whenever the bank shot off that side wall is clear, turn to it and kick
SIDE_EDGE = 30.0            # cm from the side line
SIDE_X = field.PLAY_W / 2 - FIELD_MARGIN   # robot centre x while carrying up the side line
SIDE_SPD = 0.6
SIDE_CORNER_Y = field.ATTACK_GOAL_Y - 20.0   # robot y at their corner, and while lining up along their base line
SIDE_LINEUP_X = field.PENALTY_W / 2 + 2.0    # lining up stops at this robot x (beside their penalty area): swing anyway
SIDE_LINEUP_SPD = 0.4
SIDE_MAX_TIME = 8.0         # then swing round and shoot anyway
BANK_SHOT = False           # side carry takes bank shots (off: it only carries up the side line)
BANK_E = 0.5                # TUNE: wall bounce (ball speed off the wall / speed into it, straight-on); measure with
                            # measure_physics.py ball, the same as the sim's BALL_BOUNCE
BANK_WALL_MIN = 10.0        # cm from the ball centre to the wall: closer than this, no bank shot (the ball jams)
BANK_ROOM = 4.0             # cm the bank shot path must clear robots by (beyond touching)
BANK_MIN_SPEED = 60.0       # cm/s the ball must still have at their goal line, from a full kick
BANK_TOL = math.radians(8)  # facing error allowed when kicking the bank shot
BANK_TURN_SPD = 0.3         # speed while turning to the bank shot
BANK_COMMIT = 0.8           # s it keeps turning to a bank shot once seen, kicking only while it is still clear
BACK_CARRY = True           # ball caught facing our goal: back up the field toward their corner on that side with the
                            # ball held (still facing our goal); as soon as the ball has a clear shot from where it is,
                            # swing round the ball and shoot
BACK_FY = -0.3              # facing further back than this (forward y) = facing our goal
BACK_SPD = 0.6
SHIELD = True               # side carry with an opponent within SHIELD_DIST or charging at us (not one partly in their
                            # penalty area): keep going up the side line but face our goal, turned as little as needed
                            # for our body to hide the ball from every opponent within SHIELD_SEE_RANGE; the back carry
                            # also faces such a heading
SHIELD_DIST = 2 * R + 10.0  # cm between robot centres
SHIELD_SEE_RANGE = 100.0    # cm: opponents this close must not be able to see the ball
SHIELD_STEP = math.radians(10)
BACK_CORNER_IN = 40.0       # cm from their goal line: the corner point it backs toward
BACK_MAX_TIME = 5.0         # then swing round and shoot anyway
BACK_SHOT_RANGE = 90.0      # cm from the ball to their goal: a shot further out does not count
BACK_SHOT_ROOM = 6.0        # cm the shot from the ball must clear robots by
BACK_MIN_FY = 0.25          # the shot line from the ball must point at least this much up the field (unit vector y)
PIVOT_DS = (R + cfg.BALL_RADIUS, 9.0, 6.0, 3.0)   # swing round a point this far ahead of the robot centre, the
                            # first that has room (at R + ball radius the ball stays put; 0 = turn on the spot)
PIVOT_LEAD = math.radians(15)   # how far ahead of the robot heading the position target is put on the circle
PIVOT_SPD = 0.8
PIVOT_TURN_MAX = 1.0         # TUNE: turn speed while swinging (cfg.DRIBBLE_TURN_MAX is the normal carry limit)
PIVOT_CLEAR = 2.0           # cm the robot keeps off opponents while swinging
PIVOT_X_MAX = field.PLAY_W / 2 - OUT_MARGIN - R   # robot centre limits while swinging: the robot's edge may reach
PIVOT_Y_MAX = field.PLAY_L / 2 - OUT_MARGIN - R   # the line
PIVOT_CHECK_STEP = math.radians(10)
PIVOT_MAX_TIME = 2.0
CROSS = True                # feint ran out of time or reached their base line: kick the ball across in front of their
                            # goal into the other corner (the most open of CROSS_POINTS) and go after it
CROSS_POINTS = [(x, field.ATTACK_GOAL_Y - y) for x in (30.0, 45.0, 60.0) for y in (20.0, 40.0, 60.0)]   # other side
CROSS_CORNER_Y = field.ATTACK_GOAL_Y - 30.0   # robot y that counts as the feint reaching the corner
CROSS_ROOM = 3.0            # cm the cross must clear robots by
CROSS_TOL = math.radians(10)
CROSS_MAX_TIME = 1.5


BEHIND_ANGLE = 150.0
BEHIND_RANGE = 70.0
BEHIND_GAP = R + cfg.BALL_RADIUS + 10.0
CHASE_SLOW_DIST = 25.0
CHASE_SLOW_MULTI = 0.75
ORBIT_BLEND_FRONT = 25.0
ORBIT_BLEND_WIDE = 90.0


def share(value, start, end):
    return min(1.0, max(0.0, (start - value) / (start - end)))


def tangent_orbit_angle(a, d):
    side = math.copysign(1.0, a or 1.0)
    if d <= ORBIT_DIST:
        return a + side * 90.0
    return a + side * math.degrees(math.asin(ORBIT_DIST / d))


def chase(me, ball):
    d = dist(me, ball)
    a = math.degrees(math.atan2(ball[0] - me[0], ball[1] - me[1]))

    def soften(x, B=76.0):
        return x * (1 - 1 / (1 + abs(x / B) ** 3))

    t1 = share(d, 90.0, 20.0)
    further_round = max(-180.0, min(180.0, a * CHASE_EXAGGERATE))
    ang = a + (further_round - a) * t1
    t2 = share(d, 50.0, 20.0)
    ang = ang + (180.0 * soften(ang) / soften(180.0) - ang) * t2
    orbit = tangent_orbit_angle(a, d)
    ang = ang + share(abs(a), ORBIT_BLEND_FRONT, ORBIT_BLEND_WIDE) * ((orbit - ang + 180.0) % 360.0 - 180.0)
    target = [me[0] + math.sin(math.radians(ang)) * 40, me[1] + math.cos(math.radians(ang)) * 40]
    in_our_corner = abs(ball[0]) > OUR_CORNER_X and ball[1] < field.OWN_GOAL_Y + OUR_CORNER_Y
    if FACE_BALL and in_our_corner and d <= CHASE_FACE_DIST and abs(a) > CHASE_FACE_ANGLE:
        u = unit((ball[0] - me[0], ball[1] - me[1]))
        reach = R + cfg.BALL_RADIUS - 2.0
        target = [ball[0] - u[0] * reach, ball[1] - u[1] * reach]
        spd = FACE_BALL_SPEED if d < 25 else 0.9
        return clamp_in_field(target, FIELD_MARGIN), math.radians(-a), d <= 33, spd
    if abs(a) > BEHIND_ANGLE and d < BEHIND_RANGE:
        dx = me[0] - ball[0]
        side = math.copysign(1.0, dx if abs(dx) > 2.0 else -ball[0] or 1.0)
        beside = [ball[0] + side * BEHIND_GAP, ball[1]]
        return clamp_in_field(around_ball(me, beside, ball), FIELD_MARGIN), 0.0, False, 1.0

    heading = 0.0
    if d <= CHASE_FACE_DIST and abs(a) <= CHASE_FACE_ANGLE:
        far_away = share(d, 22, 50)
        straight_ahead = max(0.0, 1 - 1.5 * abs(a) / 90)
        t = far_away * straight_ahead
        heading = math.radians(-a) * (1 - t)

    spd = 0.8 + 0.2 * share(d, 30, 45)
    if d < CHASE_SLOW_DIST:
        spd *= CHASE_SLOW_MULTI

    dribbler = d <= 33 and abs(a) <= 45
    return clamp_in_field(target, FIELD_MARGIN), heading, dribbler, spd


def past_line(ball):
    return not field.inside_play_area(ball[0], ball[1], 0.0)


def past_line_reachable(ball):
    return BALL_PAST and past_line(ball) and reachable(ball)


def edge_capture(me, ball):
    if not EDGE_CAPTURE or dist(me, ball) > EDGE_CAPTURE_RANGE:
        return None
    on_line = cfg.BALL_RADIUS + field.LINE_W
    over_x = abs(ball[0]) - (field.PLAY_W / 2 - on_line)
    over_y = abs(ball[1]) - (field.PLAY_L / 2 - on_line)
    if abs(ball[0]) <= field.GOAL_W / 2:
        over_y = -1.0
    if over_x <= 0 and over_y <= 0:
        return None
    if EDGE_SKIP_CORNERS and over_x > -EDGE_CORNER and over_y > -EDGE_CORNER and not past_line_reachable(ball):
        return None
    n = unit((math.copysign(1.0, ball[0]) if over_x > 0 else 0.0, math.copysign(1.0, ball[1]) if over_y > 0 else 0.0))
    reach = R + cfg.BALL_RADIUS - 1.0
    target = clamp_in_field([ball[0] - n[0] * reach, ball[1] - n[1] * reach], OUT_MARGIN + EDGE_WALL_GAP)
    heading = heading_for((ball[0] - me[0], ball[1] - me[1]))
    spd = EDGE_CAPTURE_SPEED if dist(me, ball) < 25 else 0.9
    return around_ball(me, target, ball), heading, True, spd


def shot_open(compass, me, centres, max_range, room=0.0):
    fx, fy = -math.sin(compass), math.cos(compass)
    if fy < 0.2:
        return False
    t = (field.ATTACK_GOAL_Y - me[1]) / fy
    cross = (me[0] + fx * t, field.ATTACK_GOAL_Y)
    in_range = 0 < t < max_range
    between_posts = abs(cross[0]) <= field.GOAL_W / 2 - cfg.BALL_RADIUS - POST_MARGIN
    if not (in_range and between_posts):
        return False
    return clearance(me, cross, centres) > room


def clear_shot(compass, me, centres, max_range):
    far = dist(me, (0.0, field.ATTACK_GOAL_Y)) > LONG_SHOT_FROM
    return shot_open(compass, me, centres, max_range, LONG_SHOT_ROOM if far else 0.0)


def head_on(me, compass, opponents):
    fwd = (-math.sin(compass), math.cos(compass))
    for o in opponents:
        d = dist(o, me)
        touching = d < 2 * R + HEAD_ON_GAP
        cos_angle = ((o[0] - me[0]) * fwd[0] + (o[1] - me[1]) * fwd[1]) / max(d, 1e-6)
        if touching and cos_angle > math.cos(HEAD_ON_ANGLE):
            return o
    return None


def charged(me, opponents, velocities):
    for o, v in zip(opponents, velocities):
        to_me = unit((me[0] - o[0], me[1] - o[1]))
        closing_speed = v[0] * to_me[0] + v[1] * to_me[1]
        if dist(o, me) < CHARGED_DIST and closing_speed > CHARGED_SPEED:
            return True
    return False


def carry_dir(me, goal, opponents, velocities):
    to_goal = math.atan2(goal[1] - me[1], goal[0] - me[0])

    near = []
    for o, v in zip(opponents, velocities):
        soon = (o[0] + v[0] * CARRY_LEAD, o[1] + v[1] * CARRY_LEAD)
        to_me = unit((me[0] - o[0], me[1] - o[1]))
        closing_speed = v[0] * to_me[0] + v[1] * to_me[1]
        if closing_speed < CARRY_CLOSING:
            continue
        if dist(soon, me) < CARRY_CONTACT_RANGE or dist(o, me) < CARRY_CONTACT_RANGE:
            near.append(math.atan2(soon[1] - me[1], soon[0] - me[0]))
    if not near:
        return (math.cos(to_goal), math.sin(to_goal))

    best = None
    n = int(CARRY_TURN_MAX / CARRY_TURN_STEP + 0.5)
    for k in sorted(range(-n, n + 1), key=abs):
        a = to_goal + k * CARRY_TURN_STEP
        worst = min(abs(angle_diff(b, a)) for b in near)
        if worst >= CARRY_FRONT_CONE:
            return (math.cos(a), math.sin(a))
        if best is None or worst > best[0]:
            best = (worst, a)
    return (math.cos(best[1]), math.sin(best[1]))


def no_contact(me, target, opponents, gap):
    """target moved so the robot does not drive toward an opponent partly in its own penalty area that is within
    gap (cm) of it."""
    v = [target[0] - me[0], target[1] - me[1]]
    for o in opponents:
        d = dist(o, me)
        if not field.partly_in_penalty(o[0], o[1], R, 1.0) or not 1e-6 < d < 2 * R + gap:
            continue
        n = ((o[0] - me[0]) / d, (o[1] - me[1]) / d)
        toward = v[0] * n[0] + v[1] * n[1]
        if toward > 0:
            v = [v[0] - toward * n[0], v[1] - toward * n[1]]
    return [me[0] + v[0], me[1] + v[1]]


def bank_shot(ball, side, centres):
    """Bank shot off the side wall on `side` (1 right, -1 left) into their goal from the ball, allowing for the wall
    keeping only BANK_E of the ball's speed across it: (kick heading, room) for the goal point whose path clears robots
    by the most, or None if no path clears them by BANK_ROOM with the ball still doing BANK_MIN_SPEED at the goal."""
    wall = side * (field.WALL_W / 2 - cfg.BALL_RADIUS)     # ball centre x when it touches the wall
    along = field.ATTACK_GOAL_Y - ball[1]
    a = abs(wall - ball[0])
    if along <= 0 or a < BANK_WALL_MIN:
        return None
    half = field.GOAL_W / 2 - cfg.BALL_RADIUS - AIM_MARGIN
    best = None
    for i in range(AIM_POINTS):
        goal = (-half + 2 * half * i / (AIM_POINTS - 1), field.ATTACK_GOAL_Y)
        c = abs(wall - goal[0])
        # into the wall: a across, t1 along; off it: BANK_E * a / t1 across per along, which must reach c in the rest
        t1 = BANK_E * a * along / (c + BANK_E * a)
        hit = (wall, ball[1] + t1)
        l1, l2 = dist(ball, hit), dist(hit, goal)
        v = CLEAR_ROLL_SPEED - CLEAR_ROLL_DECAY * l1
        v = v * math.hypot(t1, BANK_E * a) / l1 - CLEAR_ROLL_DECAY * l2
        room = min(clearance(ball, hit, centres), clearance(hit, goal, centres))
        if v >= BANK_MIN_SPEED and room > BANK_ROOM and (best is None or room > best[1]):
            best = (heading_for((hit[0] - ball[0], hit[1] - ball[1])), room)
    return best


def shield_heading(me, want, opponents):
    """The heading nearest to want (in SHIELD_STEP steps) at which our body is in the way of every opponent within
    SHIELD_SEE_RANGE seeing the held ball; if there is none, the heading pointing the ball straight away from the
    nearest of them."""
    near = [o for o in opponents if dist(o, me) < SHIELD_SEE_RANGE]
    if not near:
        return want
    reach = R + cfg.BALL_RADIUS
    for k in sorted(range(-18, 18), key=abs):
        h = want + k * SHIELD_STEP
        ball = (me[0] - math.sin(h) * reach, me[1] + math.cos(h) * reach)
        if all(seg_dist(me, o, ball)[0] < R for o in near):
            return h
    o = min(near, key=lambda o: dist(o, me))
    return heading_for((me[0] - o[0], me[1] - o[1]))


def choose_pivot(me, compass, aim, opponents, ds, way):
    """How to swing the robot from heading compass to face aim with the ball held, turning way (1 anticlockwise, -1
    clockwise): (point, d, way, sweep). It turns round point, d cm ahead of the robot centre, the first of ds (largest
    first) for which the robot centre stays within PIVOT_X_MAX / PIVOT_Y_MAX, PIVOT_CLEAR off opponents and not
    completely inside their penalty area, and the ball stays off the walls, all the way round. d 0 is turning on the
    spot; None if even that would put the ball on a wall."""
    ball_d = R + cfg.BALL_RADIUS
    for d in list(ds) + [0.0]:
        p = (me[0] - math.sin(compass) * d, me[1] + math.cos(compass) * d)
        sweep = (way * (heading_for((aim[0] - p[0], aim[1] - p[1])) - compass)) % (2 * math.pi)
        steps = int(sweep / PIVOT_CHECK_STEP) + 1
        for k in range(steps + 1):
            h = compass + way * sweep * k / steps
            f = (-math.sin(h), math.cos(h))
            c = (p[0] - f[0] * d, p[1] - f[1] * d)
            b = (p[0] + f[0] * (ball_d - d), p[1] + f[1] * (ball_d - d))
            if d and (abs(c[0]) > PIVOT_X_MAX or abs(c[1]) > PIVOT_Y_MAX
                      or any(field.fully_in_penalty(c[0], c[1], R, s) for s in (1, -1))
                      or any(dist(c, o) < 2 * R + PIVOT_CLEAR for o in opponents)):
                break
            if field.touches_wall(b[0], b[1], cfg.BALL_RADIUS, 1.0):
                break
        else:
            return p, d, way, sweep
    return None


def keep_out_of_box(target):
    front = field.OWN_GOAL_Y + field.PENALTY_D + BOX_KEEP
    if abs(target[0]) < field.PENALTY_W / 2 + BOX_KEEP and target[1] < front:
        return [target[0], front]
    return target


def meet_clear(me, plan):
    src = (plan[0], plan[1])
    d = (-math.sin(plan[2]), math.cos(plan[2]))
    roll = CLEAR_ROLL_SPEED / CLEAR_ROLL_DECAY * 0.95
    half_x, half_y = field.PLAY_W / 2 - FIELD_MARGIN, field.PLAY_L / 2 - FIELD_MARGIN
    if abs(d[0]) > 1e-6:
        roll = min(roll, max(0.0, (math.copysign(half_x, d[0]) - src[0]) / d[0]))
    if abs(d[1]) > 1e-6:
        roll = min(roll, max(0.0, (math.copysign(half_y, d[1]) - src[1]) / d[1]))
    s = roll
    for i in range(int(CLEAR_MEET_MIN), int(roll), 5):
        p = (src[0] + d[0] * i, src[1] + d[1] * i)
        ball_t = -math.log(1.0 - i * CLEAR_ROLL_DECAY / CLEAR_ROLL_SPEED) / CLEAR_ROLL_DECAY
        if dist(me, p) / CLEAR_MEET_SPEED <= ball_t:
            s = i
            break
    p = (src[0] + d[0] * s, src[1] + d[1] * s)
    cross = (me[0] - src[0]) * d[1] - (me[1] - src[1]) * d[0]
    side = 1.0 if cross >= 0 else -1.0
    target = [p[0] + d[1] * side * CLEAR_MEET_SIDE, p[1] - d[0] * side * CLEAR_MEET_SIDE]
    return clamp_in_field(target, FIELD_MARGIN)


class StrikerStrategy:

    def __init__(self):
        self.fallback = StrikerFallback()
        self.rough = RoughFrame()
        self.avoid = Avoider()
        self.kick = False
        self.captured_at = None
        self.speed = {}
        self.chasing = True
        self.botstate = 0
        self.phase = ""
        self.command = 0
        self.possession = None
        self.facing_since = None
        self.won_at = None
        self.feint_since = None
        self.feint_side = None
        self.turn_away_side = None
        self.edge_at = None
        self.last_ball = None
        self.ka_dir = None
        self.ka_back = False
        self.mode = None
        self.mode_since = None
        self.mode_side = None
        self.pivot = None
        self.pivot_since = None
        self.bank_at = None
        self.bank_face = None
        self.cross_since = None
        self.cross_side = None
        self.mate_mem = MateMemory()
        self.goalie_on = False
        self.box_guard = BoxGuard()

    def reset(self):
        self.fallback.reset()
        self.rough.reset()
        self.last_ball = None
        self.facing_since = None
        self.won_at = None

    def update(self, world, compass, mate, line_touches):
        view = None if world.pose is not None and world.pose.confident else self.rough.view(world, mate)
        world = view or world
        out = self._update(world, compass, mate, line_touches)
        self.kick = settled_kick(self, world)
        if view is not None:
            self.phase = "rough " + self.phase
        return self.box_guard(out, world.pose, {-1: box_limit(partly_ok=not self.goalie_on), 1: box_limit()})

    def _update(self, world, compass, mate, line_touches):
        mate = self.mate_mem(mate)
        pose = world.pose
        self.kick = False
        self.command = 0
        self.possession = possession(world, mate)

        if pose is None or not pose.confident:
            mate_on = mate.get("bot active") if mate else None
            out = self.fallback.update(world, compass, mate_on, line_touches)
            self.botstate = 10 + self.fallback.botstate
            self.speed = self.fallback.speed
            self.kick = getattr(self.fallback, "kick", False)
            self.phase = "fallback"
            self.chasing = self.fallback.botstate in (1, 2)
            return out

        me = (pose.x, pose.y)
        ball = world.ball_field
        if ball is None and world.ball_in_capture:
            fwd = (-math.sin(compass), math.cos(compass))
            ball = (me[0] + fwd[0] * (R + cfg.BALL_RADIUS), me[1] + fwd[1] * (R + cfg.BALL_RADIUS))
        if ball is not None:
            self.last_ball = ball
        if not world.ball_in_capture:
            self.won_at = None
        centres = obstacle_centres(me, world.obstacles_field)
        goalie_on = mate_active(mate)
        self.goalie_on = goalie_on
        self.speed = {}

        if ball is None:
            self.chasing = False
            dribbler = False
            spots = list(field.NEUTRAL_SPOTS) if me[1] > 0 else []
            target, heading = self.no_ball(me, centres + spots, goalie_on)
        elif self.meeting_clear(world, mate, me, ball, goalie_on):
            target = self.avoid(me, meet_clear(me, mate["clear"]), centres)
            heading = heading_for((0.0 - me[0], field.ATTACK_GOAL_Y - me[1]))
            dribbler = False
            self.chasing = True
            self.speed = {"spd_multi": 1.0}
            self.botstate, self.phase = 2, "meet clear"
        else:
            target, heading, dribbler = self.attack(world, compass, me, ball)
            self.chasing = True
            self.botstate = 1 if world.ball_in_capture else 2
            if self.phase not in ("edge capture", "turn away", "pivot", "pivot turn"):
                target = clamp_in_field(target, FIELD_MARGIN)
            if NO_CONTACT:
                target = no_contact(me, target, world.opponents, NO_CONTACT_GAP)

        if goalie_on:
            target = keep_out_of_box(target)
        return rel(target, pose), heading, dribbler

    @staticmethod
    def meeting_clear(world, mate, me, ball, goalie_on):
        if not (CLEAR_SHARE and goalie_on and mate and mate.get("clear")) or world.ball_in_capture:
            return False
        cam = getattr(world, "last_cam_ball", None)
        if (cam is not None and cam[1] is not None and time.monotonic() - cam[2] < CLEAR_SEEN_TIME
                and dist(cam[1], mate["clear"]) > CLEAR_GONE_D and math.hypot(*world.ball_vel) < CLEAR_GONE_SPEED):
            return False
        return bool(mate.get("has ball")) or dist(me, ball) > CLEAR_MEET_NEAR

    def no_ball(self, me, centres, goalie_on):
        heading = 0.0
        if not goalie_on:
            self.botstate, self.phase = 3, "defend"
            return [0.0, field.OWN_GOAL_Y + GUARD_RADIUS + 10], heading
        self.botstate = 0
        spot = nearest_spot(self.last_ball) if self.last_ball is not None else (0.0, 0.0)
        self.phase = "wait"
        if dist(me, WAIT_POS) > 30:
            self.speed = {"spd_min": 0.6}
        return self.avoid(me, [spot[0], spot[1] - NEUTRAL_WAIT], centres), heading

    @staticmethod
    def in_their_box(p, margin=0.0):
        return abs(p[0]) <= field.PENALTY_W / 2 - margin and p[1] >= field.ATTACK_GOAL_Y - field.PENALTY_D + margin

    @classmethod
    def box_opponents(cls, world, me):
        if not cls.in_their_box(me):
            return list(world.opponents)
        return [o for o in world.opponents if cls.in_their_box(o)]

    @classmethod
    def box_centres(cls, world, me):
        centres = obstacle_centres(me, world.obstacles_field)
        if not cls.in_their_box(me):
            return centres
        return [c for c in centres if cls.in_their_box(c)]

    @staticmethod
    def box_corner(me):
        side = math.copysign(1.0, me[0] or 1.0)
        return [side * (field.PENALTY_W / 2 - 10.0), field.ATTACK_GOAL_Y - GOALIE_LINE_D]

    def carry_target(self, me, goal):
        corner = self.box_corner(me)
        if CARRY_AIM_CORNER and me[1] < corner[1] - CORNER_REACHED:
            return corner
        return goal

    def feint(self, world, compass, me, ball, goal, centres, now):
        if self.feint_since == 0 or not world.opponents or dist(me, goal) > FEINT_RANGE:
            return None
        keeper = min(world.opponents, key=lambda o: dist(o, goal))
        if dist(keeper, goal) > FEINT_KEEPER_D or keeper[1] < me[1] + R:
            return None
        if self.feint_since is None:
            self.feint_since = now
            mid = abs(keeper[0]) < FEINT_MID
            self.feint_side = math.copysign(1.0, (me[0] if mid else keeper[0]) or 1.0)
        elif now - self.feint_since > FEINT_MAX_TIME or (CROSS and me[1] > CROSS_CORNER_Y):
            self.feint_since = 0
            if not CROSS:
                return None
            self.cross_since, self.cross_side = now, -self.feint_side
            return self.cross(compass, me, ball, centres, now)
        side = self.feint_side
        aim = (-side * (field.GOAL_W / 2 - FEINT_AIM_IN), field.ATTACK_GOAL_Y)
        heading = heading_for((aim[0] - me[0], aim[1] - me[1]))
        if shot_open(compass, me, centres, FEINT_RANGE + 20.0, FEINT_ROOM):
            self.kick = True
        post = (side * field.GOAL_W / 2, field.ATTACK_GOAL_Y)
        u = unit((post[0] - me[0], post[1] - me[1]))
        self.speed = {"spd_multi": FEINT_SPD}
        self.phase = "feint"
        return [me[0] + u[0] * 40, me[1] + u[1] * 40], heading, True

    def cross(self, compass, me, ball, centres, now):
        """CROSS: turn to the most open of CROSS_POINTS on the cross side and kick once facing it with the path clear
        (or shoot if the shot opens). None after CROSS_MAX_TIME."""
        if now - self.cross_since > CROSS_MAX_TIME:
            self.cross_since = 0
            return None
        points = [(self.cross_side * x, y) for x, y in CROSS_POINTS]
        aim = max(points, key=lambda p: clearance(ball, p, centres))
        face = heading_for((aim[0] - me[0], aim[1] - me[1]))
        if shot_open(compass, me, centres, FEINT_RANGE + 20.0, FEINT_ROOM):
            self.kick = True
        elif clearance(ball, aim, centres) > CROSS_ROOM and abs(angle_diff(face, compass)) < CROSS_TOL:
            self.kick = True
        self.speed = {"spd_multi": BANK_TURN_SPD}
        self.phase = "cross"
        return [me[0], me[1]], face, True

    def side_carry(self, world, compass, me, ball, centres, now):
        """SIDE_CARRY: up the side line to their corner facing the side wall, then back along their base line (still
        facing the wall) until the ball has a clear shot or the robot reaches SIDE_LINEUP_X, then pivot_shot. With
        BANK_SHOT, when the bank shot off that side wall is clear, turn to it (for up to BANK_COMMIT after it was last
        clear) and kick when facing it. None once the swing has run out of time."""
        if self.mode_since is None:
            self.mode_since, self.mode_side = now, math.copysign(1.0, ball[0] or 1.0)
        side = self.mode_side
        if self.pivot_since is None:
            bank = bank_shot(ball, side, centres) if BANK_SHOT else None
            for _ in range(2):      # the held ball moves as the robot turns: aim from where it will be at the kick
                if bank is None:
                    break
                held = (me[0] - math.sin(bank[0]) * (R + cfg.BALL_RADIUS), me[1] + math.cos(bank[0]) * (R + cfg.BALL_RADIUS))
                bank = bank_shot(held, side, centres)
            if bank is not None:
                self.bank_at, self.bank_face = now, bank[0]
            if self.bank_at is not None and now - self.bank_at < BANK_COMMIT:
                if bank is not None and abs(angle_diff(bank[0], compass)) < BANK_TOL:
                    self.kick = True
                self.speed = {"spd_multi": BANK_TURN_SPD}
                self.phase = "bank shot"
                return [me[0], me[1] + 10.0], self.bank_face, True
            wall = heading_for((side, 0.0))
            if me[1] < SIDE_CORNER_Y - 5.0:
                self.speed = {"spd_multi": SIDE_SPD}
                self.phase = "side carry"
                if SHIELD and self.contested(world, me):
                    wall = shield_heading(me, heading_for((0.0, -1.0)), world.opponents)
                    self.phase = "side shield"
                return [side * SIDE_X, min(me[1] + 40.0, SIDE_CORNER_Y)], wall, True
            lined_up = self.back_shot(ball, centres) is not None
            if not lined_up and side * me[0] > SIDE_LINEUP_X and now - self.mode_since < SIDE_MAX_TIME:
                self.speed = {"spd_multi": SIDE_LINEUP_SPD}
                self.phase = "side line up"
                return [me[0] - side * 40.0, SIDE_CORNER_Y], wall, True
            self.pivot_since = now
        return self.pivot_shot(world, compass, me, ball, centres, now)

    def back_carry(self, world, compass, me, ball, centres, now):
        """BACK_CARRY: back up toward their corner on this side facing away from it (SHIELD: hiding the ball), until the ball has a clear shot
        (back_shot), the corner is reached or BACK_MAX_TIME is up; then swing round and shoot (pivot_shot)."""
        if self.mode_since is None:
            self.mode_since, self.mode_side = now, math.copysign(1.0, me[0] or ball[0] or 1.0)
        if self.pivot_since is None:
            corner = (self.mode_side * (field.PLAY_W / 2 - FIELD_MARGIN), field.ATTACK_GOAL_Y - BACK_CORNER_IN)
            if (self.back_shot(ball, centres) is None and now - self.mode_since < BACK_MAX_TIME
                    and dist(me, corner) > 10.0):
                u = unit((corner[0] - me[0], corner[1] - me[1]))
                self.speed = {"spd_multi": BACK_SPD}
                self.phase = "back carry"
                face = heading_for((-u[0], -u[1]))
                if SHIELD:
                    face = shield_heading(me, face, world.opponents)
                return [me[0] + u[0] * 40, me[1] + u[1] * 40], face, True
            self.pivot_since = now
        return self.pivot_shot(world, compass, me, ball, centres, now)

    def pivot_shot(self, world, compass, me, ball, centres, now):
        """Swing round a point ahead of the robot (choose_pivot, the way with most room, else the shorter way) to face
        the most open point of their goal, kicking once the shot is open. None after PIVOT_MAX_TIME."""
        if now - self.pivot_since > PIVOT_MAX_TIME:
            return None
        if shot_open(compass, me, centres, OPEN_SHOT_RANGE):
            self.kick = True
        if self.pivot is None:
            aim = self.back_shot(ball, centres) or best_aim(ball, centres)[0]
            ways = [choose_pivot(me, compass, aim, world.opponents, PIVOT_DS, w) for w in (1, -1)]
            ways = [w for w in ways if w is not None]
            self.pivot = max(ways, key=lambda w: (w[1], -w[3]), default=None)
        if self.pivot is None:
            self.speed = {"spd_multi": BANK_TURN_SPD}
            self.phase = "pivot make room"
            return [me[0] * 0.8, me[1] - 10.0], compass, True
        p, d, way, _ = self.pivot
        aim, _ = best_aim(p, centres)
        error = angle_diff(heading_for((aim[0] - p[0], aim[1] - p[1])), compass)
        if way * error < 0 and abs(error) > PIVOT_LEAD:
            error += way * 2 * math.pi
        h = compass + math.copysign(min(abs(error), PIVOT_LEAD), error)
        self.speed = {"spd_multi": PIVOT_SPD, "turn_max": PIVOT_TURN_MAX}
        self.phase = "pivot" if d else "pivot turn"
        target = [p[0] + math.sin(h) * d, p[1] - math.cos(h) * d]
        return target, compass + math.copysign(min(abs(error), math.radians(170)), error), True

    @staticmethod
    def contested(world, me):
        """An opponent (not one partly in their penalty area) within SHIELD_DIST of us, or charging at us."""
        pairs = [(o, v) for o, v in zip(world.opponents, world.opponent_vel)
                 if not field.partly_in_penalty(o[0], o[1], R, 1)]
        return (any(dist(o, me) < SHIELD_DIST for o, _ in pairs)
                or charged(me, [o for o, _ in pairs], [v for _, v in pairs]))

    @staticmethod
    def back_shot(ball, centres):
        """The most open point of their goal within BACK_SHOT_RANGE of the ball if that shot clears robots by over
        BACK_SHOT_ROOM and points at least BACK_MIN_FY up the field, else None."""
        aim, room = best_aim(ball, centres, BACK_SHOT_RANGE)
        u = unit((aim[0] - ball[0], aim[1] - ball[1]))
        return aim if room > BACK_SHOT_ROOM and u[1] > BACK_MIN_FY else None

    def _keep_away(self, world, compass, me, goal):
        """keep_away.KEEP_AWAY: drive with the ball wherever there is most room, kicking only a sure goal."""
        centres = self.box_centres(world, me)
        d, face, _, self.ka_back = keep_away.choose(me, compass, world.opponents, world.opponent_vel, self.ka_dir,
                                                    field, R, self.ka_back)
        self.ka_dir = d
        to_goal = heading_for((goal[0] - me[0], goal[1] - me[1]))
        if (dist(me, goal) < keep_away.KA_SHOT_RANGE and abs(angle_diff(to_goal, compass)) < CARRY_FACING
                and clear_shot(compass, me, centres, keep_away.KA_SHOT_RANGE)):
            self.kick = True
        self.speed = {"spd_multi": keep_away.KA_BACK_SPD if self.ka_back else keep_away.KA_SPD}
        self.phase = "keep away backwards" if self.ka_back else "keep away"
        return [me[0] + d[0] * 40, me[1] + d[1] * 40], heading_for(face), True

    def _go_for_ball(self, world, me, ball):
        if BALL_PAST and past_line(ball) and not reachable(ball):
            spot = min(field.NEUTRAL_SPOTS, key=lambda p: dist(p, ball))
            self.phase = "wait spot"
            target = self.avoid(me, [spot[0], spot[1] - NEUTRAL_WAIT], obstacle_centres(me, world.obstacles_field))
            return target, 0.0, False
        target, heading, dribbler, spd = chase(me, ball)
        edge = edge_capture(me, ball)
        if edge is not None:
            target, heading, dribbler, spd = edge
            self.speed = {"spd_multi": spd}
            self.phase = "edge capture"
            self.edge_at = time.monotonic()
            return target, heading, dribbler
        self.phase = "chase"
        self.speed = {"spd_multi": spd}
        return target, heading, dribbler

    def attack(self, world, compass, me, ball):
        goal = (0.0, field.ATTACK_GOAL_Y)
        heading = heading_for((goal[0] - me[0], goal[1] - me[1]))

        if not world.ball_in_capture:
            self.facing_since = None
            self.feint_since = None
            self.turn_away_side = None
            self.mode = self.mode_since = self.pivot = self.pivot_since = self.bank_at = self.cross_since = None
            return self._go_for_ball(world, me, ball)

        fwd = (-math.sin(compass), math.cos(compass))
        now = time.monotonic()
        if self.mode is None:
            if keep_away.KEEP_AWAY:
                self.mode = "none"
            elif BACK_CARRY and fwd[1] < BACK_FY:
                self.mode = "back"
            elif SIDE_CARRY and abs(ball[0]) > field.PLAY_W / 2 - SIDE_EDGE and me[1] < SIDE_CORNER_Y:
                self.mode = "side"
            else:
                self.mode = "none"
        if self.mode in ("back", "side"):
            centres = obstacle_centres(me, world.obstacles_field)
            if self.mode == "back":
                out = self.back_carry(world, compass, me, ball, centres, now)
            else:
                out = self.side_carry(world, compass, me, ball, centres, now)
            if out is not None:
                return out
            self.mode = "done"
            self.edge_at = None
        just_edge = self.edge_at is not None and now - self.edge_at < TURN_EDGE_TIME
        self.edge_at = None
        if self.turn_away_side is None and TURN_AFTER_EDGE and just_edge and self.mode == "none":
            self.turn_away_side = math.copysign(1.0, me[0] or 1.0)
        if self.turn_away_side is not None:
            if abs(angle_diff(heading, compass)) > TURN_AWAY_DONE:
                side = self.turn_away_side
                face = heading_for((side, 0.0)) if fwd[1] < TURN_AWAY_SIDE_FY else heading
                self.speed = {"spd_multi": TURN_AWAY_SPEED}
                self.phase = "turn away"
                return [me[0], me[1]], face, True
            self.turn_away_side = None

        ho = head_on(me, compass, self.box_opponents(world, me))
        if ho is not None:
            fwd = (-math.sin(compass), math.cos(compass))
            cross = (ho[0] - me[0]) * fwd[1] - (ho[1] - me[1]) * fwd[0]
            side = 1.0 if cross < 0 else -1.0
            sideways = (fwd[1] * side, -fwd[0] * side)
            self.speed = {"spd_multi": 1.0}
            self.phase = "slip past"
            target = [me[0] + sideways[0] * SLIP_SIDE + fwd[0] * SLIP_FORWARD,
                      me[1] + sideways[1] * SLIP_SIDE + fwd[1] * SLIP_FORWARD]
            return target, heading, True
        if keep_away.KEEP_AWAY:
            return self._keep_away(world, compass, me, goal)

        centres = self.box_centres(world, me)
        if CROSS and self.cross_since:
            out = self.cross(compass, me, ball, centres, now)
            if out is not None:
                return out
        if FEINT:
            out = self.feint(world, compass, me, ball, goal, centres, now)
            if out is not None:
                return out
        if self.won_at is None:
            self.won_at = now
        just_won_it = now - self.won_at < QUICK_SHOT_TIME
        if just_won_it and clear_shot(compass, me, centres, QUICK_SHOT_RANGE):
            self.kick = True
        pairs = [(o, v) for o, v in zip(world.opponents, world.opponent_vel)
                 if not self.in_their_box(me) or self.in_their_box(o)]
        opps, vels = [o for o, _ in pairs], [v for _, v in pairs]
        u = carry_dir(me, self.carry_target(me, goal), opps, vels)
        carry_heading = heading_for(u)
        self.speed = {"spd_multi": 1.0}
        self.phase = "carry"
        if charged(me, opps, vels) and clear_shot(compass, me, centres, OPEN_SHOT_RANGE):
            self.kick = True
        facing_err = abs(angle_diff(heading, compass))
        if facing_err < CARRY_FACING:
            if not self.facing_since:
                self.facing_since = now
            if now - self.facing_since > CARRY_KICK_HOLD and dist(me, goal) < CARRY_KICK_RANGE:
                self.kick = True
        else:
            self.facing_since = None
        target = [me[0] + u[0] * 40, me[1] + u[1] * 40]
        return target, carry_heading, True


if __name__ == "__main__":
    # bank shot: mirrored sides mirror the heading, it turns toward the wall, and a robot on the path blocks it
    b = (64.0, 0.0)
    right, left = bank_shot(b, 1.0, []), bank_shot((-64.0, 0.0), -1.0, [])
    assert right and left and abs(right[0] + left[0]) < 1e-9 and right[0] < 0
    hit_y = b[1] + (field.WALL_W / 2 - cfg.BALL_RADIUS - b[0]) / math.tan(-right[0])
    assert bank_shot(b, 1.0, [(85.0, hit_y)]) is None or bank_shot(b, 1.0, [(85.0, hit_y)])[1] < right[1]
    # pivot: open field swings round the ball; hard against the side wall it can't
    assert choose_pivot((0.0, 0.0), math.pi, (0.0, 100.0), [], PIVOT_DS, 1)[1] == PIVOT_DS[0]
    # shield: an opponent straight behind the ball side turns the ball away from it; none near keeps the heading
    assert shield_heading((0.0, 0.0), math.pi, []) == math.pi
    h = shield_heading((0.0, 0.0), math.pi, [(0.0, -40.0)])
    assert math.cos(h) > 0.0      # ball now points up the field (away from the opponent below)
    print("ok")
