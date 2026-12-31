"""What the robots decide to do on the RCJA field: StrikerStrategy and GoalieStrategy.
Each update() takes the World and answers: where to go, which way to face, dribbler on or off, kick or not."""
import math
import time

import field
import keep_away
import robot_config as cfg
from strategy_fallback import GoalieFallback, RoughFrame, StrikerFallback
from utils import Hysteresis

R = cfg.ROBOT_RADIUS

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

GUARD_RADIUS = min(field.PENALTY_D - 5.0, 25.0)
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
SEAL_X = field.GOAL_W / 2 + 2.0
SEAL_Y = 25.0
SEAL_OPP = 45.0
SEAL_KEEP_X = field.GOAL_W / 2 - 6.0
SEAL_POST_X = field.GOAL_W / 2 - 2.0
SEAL_INNER_X = field.GOAL_W / 2 - 6.0
SEAL_INNER_KEEP_X = field.GOAL_W / 2 - 10.0
GOALIE_FACE_MAX = math.radians(70)
GOALIE_CLEAR_PATH = 60.0
GOALIE_KICK_TURN = math.radians(60)
GOALIE_KICK_CLEAR = 50.0
PRESSED_GAP = 45.0
PASS_SIDE = 30.0
PASS_AHEAD = 20.0
PASS_TOL = 0.25
PUSHBACK_GAP = 6.0
PUSHBACK_ANGLE = math.radians(50)
GOALIE_MAX_OUT = 12.0
PUSHBACK_REACH = 40.0
GOALIE_KICK_OUT = True
GOALIE_OUT_UP = 0.3
GOALIE_KICK_OUT_TOL = 0.4
GOALIE_OUT_CLEAR = 60.0
GOALIE_ORBIT_SPD_MIN = 0.5
KICK_OUT_TRACK = True       # in a pushing fight: keep moving onto the goal-to-ball line right behind the ball (follow it
                            # when it is slid sideways) instead of standing still while turning to kick it out
KICK_OUT_PRESS = 2.0        # cm the tracking point is pushed into the ball
GOALIE_QUICK_KICK = True    # goalie with the ball: kick as soon as the kick line misses every robot and points up the
                            # field, instead of first turning all the way to the planned clearing direction
GOALIE_QUICK_FY = 0.0       # the kick line must point at least this much up the field (unit vector y)
GOALIE_QUICK_PATH = 35.0    # cm of kick line that must miss every robot
GOALIE_PIVOT = True         # goalie turning with the ball: swing round a point ahead of its centre (choose_pivot, at
                            # best the ball centre so the ball stays still) instead of turning on the spot
GOALIE_PIVOT_TURN = 0.6     # turn_max while swinging round the ball centre (on the spot it is cfg.DRIBBLE_TURN_MAX)
GOALIE_QUICK_FY = 0.0       # the kick line must point at least this much up the field (unit vector y)
GOALIE_QUICK_PATH = 35.0    # cm of kick line that must miss every robot
TAKE_UP = 5.0               # a still or loose ball up to this many cm in front of where the striker has to stop (keep_out_of_box)
                            # is the goalie's, if it is closer to it than every opponent
KICK_IN_X = 5.0             # the ball counts as in front of the kicker within this many cm sideways of the robot's middle
KICK_IN_Y = R + 2.5         # ... and its near side at most this far ahead of the robot centre
CHALLENGE_DIST = 70.0       # cm from our goal centre: an opponent with the ball closer than this is tackled
CHALLENGE_UP = 40.0
PUSHER_DIST = 28.0
PUSHER_SPEED = 10.0
OPP_ON_BALL = 12.0
CLEAR_AWAY_Y = field.OWN_GOAL_Y + 50.0
CLEAR_OUT_X = 15.0
CONTEST_DIST = 8.0
PUSH_MULTI = 1.0
WAIT_POS = (0.0, -22.0)
BALL_OUT_MARGIN = 1.0
OUT_SOON_DIST = 15.0
OUT_SOON_SPEED = 0.0
RESTART_WAIT = 4.0
NEUTRAL_WAIT = R + 11.0
RESTART_FAST_DIST = 30.0    # cm: further than this from the restart waiting point, drive there at full speed


def ball_at_kicker(world):
    """True when the ball is close enough for a kick to hit it (ball_in_capture is already True a few cm earlier and
    for a moment after the ball has gone)."""
    b = world.ball_robot
    return b is not None and abs(b[0]) <= KICK_IN_X and b[1] <= KICK_IN_Y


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


def clear_aim(ball):
    if abs(ball[0]) > CLEAR_OUT_X:
        return (math.copysign(field.PLAY_W / 2 + 30.0, ball[0]), ball[1] + 15.0)
    away = unit((ball[0], ball[1] - field.OWN_GOAL_Y))
    away = unit((away[0], away[1] + 1.0))
    return (ball[0] + away[0] * 100.0, ball[1] + away[1] * 100.0)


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


def ball_out(ball):
    return not field.inside_play_area(ball[0], ball[1], -BALL_OUT_MARGIN)


def going_out(ball, vel):
    if ball_out(ball):
        return True
    if field.inside_play_area(ball[0], ball[1], OUT_SOON_DIST):
        return False
    if abs(ball[0]) > field.PLAY_W / 2 - OUT_SOON_DIST:
        n = (math.copysign(1.0, ball[0]), 0.0)
    else:
        n = (0.0, math.copysign(1.0, ball[1]))
    speed_outwards = vel[0] * n[0] + vel[1] * n[1]
    return speed_outwards > OUT_SOON_SPEED


def restart_spot(ball):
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
    return (side * (field.PLAY_W / 2 + 30.0), ball[1] + CHALLENGE_UP)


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
            return {"bot active": 1}
        return mate


def mate_active(mate):
    return bool(mate) and mate.get("bot active") == 1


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
        self.sealing = False
        self.alone = None
        self.avoid = Avoider()
        self.mate_mem = MateMemory()

    def reset(self):
        self.fallback.reset()
        self.rough.reset()
        self.botstate_hyst.reset()

    def update(self, world, compass, mate, line_touches):
        mate = self.mate_mem(mate)
        view = None if world.pose is not None and world.pose.confident else self.rough.view(world, mate)
        out = self._update(view or world, compass, mate, line_touches)
        self.kick = self.kick and ball_at_kicker(world)
        if view is not None:
            self.phase = "rough " + self.phase
        return out

    def _update(self, world, compass, mate, line_touches):
        pose = world.pose
        self.kick = False
        self.possession = possession(world, mate)
        if pose is None or not pose.confident:
            return self._use_fallback(world, compass, mate, line_touches)

        me = (pose.x, pose.y)
        ball = world.ball_field
        goal = (0.0, field.OWN_GOAL_Y)
        if not mate_active(mate):
            return self._play_alone(world, compass, mate, line_touches)
        self.alone = None

        self._update_botstate(world, me, ball, goal)
        centres = obstacle_centres(me, world.obstacles_field)
        action = self._seal_post(world, me, ball, centres, pose) or self._handle_shover(world, compass, me, ball, centres, pose)
        if action:
            return action
        self.speed = {}
        return (self._block_shot(world, me, ball, centres, pose)
                or self._play_botstate(world, compass, mate, me, ball, goal, centres, pose))

    def _use_fallback(self, world, compass, mate, line_touches):
        mate_on = mate.get("bot active") if mate else None
        out = self.fallback.update(world, compass, None, mate_on, line_touches)
        self.botstate = 10 + self.fallback.botstate
        self.speed = self.fallback.speed
        self.chasing = self.fallback.chasing
        self.kick = getattr(self.fallback, "kick", False)
        self.phase = "fallback"
        return out

    def _play_alone(self, world, compass, mate, line_touches):
        if self.alone is None:
            self.alone = StrikerStrategy()
        out = self.alone.update(world, compass, mate, line_touches)
        self.kick = self.alone.kick
        self.speed = self.alone.speed
        self.chasing = self.alone.chasing
        self.botstate = self.alone.botstate
        self.phase = "alone: " + self.alone.phase
        return out

    def _raw_botstate(self, world, me, ball, goal):
        if ball is None:
            return 0
        if ball_out(ball):
            return 4
        if world.ball_in_capture and self.has_dribbler and self.carrier(ball, world.opponents) is None:
            return 1
        in_box = abs(ball[0]) < field.PENALTY_W / 2 and ball[1] < field.OWN_GOAL_Y + field.PENALTY_D
        opp_on_ball = self.possession == "them"
        pushed_at_goal = dist(ball, goal) < PUSHER_DIST and world.ball_vel[1] < -PUSHER_SPEED
        if opp_on_ball and dist(ball, goal) < CHALLENGE_DIST:
            return 2
        if opp_on_ball and not pushed_at_goal:
            return 3
        if in_box and dist(me, ball) < DANGER_DIST:
            return 2
        if self.striker_kept_out(ball) and dist(me, ball) < min((dist(o, ball) for o in world.opponents), default=1e9):
            return 2
        return 3

    @staticmethod
    def striker_kept_out(ball):
        """The striker can't get behind this ball: keep_out_of_box stops it in front of our penalty box."""
        return (abs(ball[0]) < field.PENALTY_W / 2 + BOX_KEEP + 10.0
                and ball[1] < field.OWN_GOAL_Y + field.PENALTY_D + BOX_KEEP + TAKE_UP)

    def _update_botstate(self, world, me, ball, goal):
        raw = self._raw_botstate(world, me, ball, goal)
        too_far_out = me[1] > field.OWN_GOAL_Y + field.PENALTY_D + GOALIE_MAX_OUT
        if raw == 2 and too_far_out:
            raw = 3
        self.botstate = self.botstate_hyst.update(raw)
        if ball is None and self.botstate != 0:
            self.botstate = 0
        self.chasing = self.botstate in (1, 2)

    def _face_ball(self, me, ball):
        face = heading_for((ball[0] - me[0], ball[1] - me[1]))
        return max(-GOALIE_FACE_MAX, min(GOALIE_FACE_MAX, face))

    def _seal_post(self, world, me, ball, centres, pose):
        self.sealing = (ball is not None and not world.ball_in_capture
                        and self.wide_threat(ball, centres, SEAL_KEEP_X if self.sealing else SEAL_X))
        if not self.sealing:
            return None
        heading = self._face_ball(me, ball)
        target = around_ball(me, self.seal_spot(ball), ball)
        self.speed = {"spd_multi": 1.0, "smooth": GUARD_SMOOTH}
        self.phase = "seal post"
        return rel(target, pose), heading, False

    def _handle_shover(self, world, compass, me, ball, centres, pose):
        pusher = shover(me, ball, centres) if ball is not None else None
        if pusher is None:
            self.out_side = None
            return None
        if GOALIE_KICK_OUT and world.ball_in_capture and self.has_dribbler:
            other_robots = [c for c in centres if c is not pusher]
            self.out_side = kick_out_side(me, ball, other_robots, self.out_side, shover=pusher)
            heading = heading_for((self.out_side, GOALIE_OUT_UP))
            self.kick = abs(angle_diff(heading, compass)) < GOALIE_KICK_OUT_TOL or self.quick_kick(me, compass, centres)
            self.speed = {}
            self.phase = "kick out"
            if KICK_OUT_TRACK:
                u = unit((ball[0], ball[1] - field.OWN_GOAL_Y))
                back = R + cfg.BALL_RADIUS - KICK_OUT_PRESS
                self.speed = {"spd_multi": 1.0}
                return rel([ball[0] - u[0] * back, ball[1] - u[1] * back], pose), heading, True
            return rel(list(me), pose), heading, True
        d = unit((pusher[0] - me[0], pusher[1] - me[1]))
        target = clamp_in_field([me[0] + d[0] * PUSHBACK_REACH, me[1] + d[1] * PUSHBACK_REACH], OUT_MARGIN)
        self.speed = {"spd_multi": 1.0}
        self.phase = "push back"
        return rel(target, pose), 0.0, False

    def _block_shot(self, world, me, ball, centres, pose):
        if ball is None or self.botstate == 1 or contested(ball, centres):
            return None
        block = self.block_point(me, ball, world.ball_vel)
        if block is None:
            return None
        target = [me[0], block[1]] if abs(block[0] - me[0]) < BLOCK_STAY else block
        heading = self._face_ball(me, ball)
        self.phase = "block"
        self.speed = {"spd_multi": min(1.0, max(0.1, dist(me, target) / BLOCK_GAIN)), "smooth": GUARD_SMOOTH}
        return rel(target, pose), heading, False

    def _play_botstate(self, world, compass, mate, me, ball, goal, centres, pose):
        dribbler = False
        if self.botstate == 0:
            target, heading = (0.0, goal[1] + GUARD_RADIUS), 0.0
            self.phase = "guard middle"
            self.speed = guard_speed(me, target)
        elif self.botstate in (3, 4):
            target, heading = self._guard_position(world, me, ball)
        else:
            aim, _ = best_aim(ball, centres)
            if self.botstate == 1 and not ball_at_kicker(world):
                target, heading, dribbler = list(ball), self._face_ball(me, ball), True
                self.speed = {"spd_multi": catch_speed(me, ball)}
                self.phase = "catch"
            elif self.botstate == 1:
                target, heading = self.clear_ball(world, compass, mate, me, aim, centres)
                dribbler = True
            else:
                target, heading, dribbler = self.take_ball(world, me, ball, aim, centres)
        return rel(target, pose), heading, dribbler

    def _guard_position(self, world, me, ball):
        if self.botstate == 3:
            watched = (ball[0] + world.ball_vel[0] * GUARD_LEAD, ball[1] + world.ball_vel[1] * GUARD_LEAD)
        else:
            watched = restart_spot(ball)
        target, heading = self.guard(me, watched)
        self.speed = guard_speed(me, target)
        if self.botstate == 3:
            target = around_ball(me, target, ball)
            self.phase = "guard"
        else:
            self.phase = "ball out"
        return target, heading

    def clear_ball(self, world, compass, mate, me, aim, centres):
        target = list(me)
        striker = mate.get("pos")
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
        choose_pivot point, PIVOT_LEAD ahead of the robot heading; target if no swing fits or the turn is small."""
        error = angle_diff(heading, compass)
        if not GOALIE_PIVOT or abs(error) < PIVOT_LEAD:
            return target
        aim = (me[0] - math.sin(heading) * 100.0, me[1] + math.cos(heading) * 100.0)
        pivot = choose_pivot(me, compass, aim, world.opponents, PIVOT_DS)
        if pivot is None or not pivot[1]:
            return target
        p, d, _ = pivot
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

    def take_ball(self, world, me, ball, aim, centres):
        defending = ball[1] < CLEAR_AWAY_Y
        if self.possession != "them":
            d = unit((ball[0] - me[0], ball[1] - me[1]))
            if d[1] > 0.2 and clearance(me, ball, centres) > 0:      # ball up the field with a free way: straight at it
                self.phase = "take"
                self.speed = {"spd_multi": catch_speed(me, ball)}
                return ([ball[0] + d[0] * 5.0, ball[1] + d[1] * 5.0], self._face_ball(me, ball),
                        dist(me, ball) < DRIBBLER_RANGE)
        if self.possession == "them":
            aim, defending = knock_out_aim(ball, me), True
        elif defending:
            aim = clear_aim(ball)
        target, heading, dribbler = self.go_for_ball(me, ball, world.ball_vel, aim, centres, defending)
        if self.phase == "orbit" and ball[1] > field.OWN_GOAL_Y + R + 3:
            target, heading = self.guard(me, ball)
            self.speed = guard_speed(me, target)
            target = around_ball(me, target, ball)
            self.phase = "guard (ball behind)"
            dribbler = False
        return target, heading, dribbler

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
        return [math.copysign(min(SEAL_POST_X, abs(ball[0]) - 2.0), ball[0]), field.OWN_GOAL_Y + R]

    @staticmethod
    def block_point(me, ball, vel):
        """Where to stop a ball rolling at our goal: the nearest point to the robot on the ball's line, never closer to
        the goal than y_line. None if it isn't a shot at our goal."""
        if vel[1] > -BLOCK_SPEED:
            return None
        y_line = field.OWN_GOAL_Y + R + 3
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
CARRY_FACING = math.radians(10)
CARRY_KICK_HOLD = 0.2
CARRY_KICK_RANGE = 70.0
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
NO_CONTACT = True           # never drive toward an opponent partly in its own penalty area within NO_CONTACT_GAP
NO_CONTACT_GAP = 35.0       # cm between the two robots
BASELINE = True             # with the ball: carry to the corner of their base line facing the most open point of their
                            # goal and shooting when open, face the side wall there, back along the base line toward
                            # their goal, then turn and shoot
BASELINE_X = field.PLAY_W / 2 - R - 2 * cfg.BALL_RADIUS - 4.0     # robot x at the corner: the ball stays in
BASELINE_Y = field.PLAY_L / 2 - FIELD_MARGIN                     # robot y at the corner
BASELINE_REACHED = 10.0     # cm from the corner point
BASELINE_WALL_TURN = 40.0   # cm from the corner where it faces the side wall
BASELINE_SPD = 1.0
BASELINE_BACK_SPD = 0.3     # backing along the base line
BASELINE_GAP = 8.0          # no-contact gap during the base line move
BASELINE_SHOT_ROOM = 6.0    # cm the best shot must clear robots by before it turns to shoot
BASELINE_MAX_TIME = 6.0
BASELINE_SLOW = 40.0        # cm from the corner where it starts slowing down (to BASELINE_SLOW_MIN of BASELINE_SPD)
BASELINE_SLOW_MIN = 0.4
BALL_IN_MARGIN = 2.0        # cm the held ball's centre keeps inside the outer edge of the white line (keep_ball_in)
BASELINE_MIN_FY = 0.25      # the shot line from the ball must point at least this much up the field (unit vector y)
PIVOT = True                # base line turn: swing round a point ahead of the robot centre with the ball held, the
                            # furthest ahead of PIVOT_DS that has room (at the ball centre the ball stays put; at 0 it
                            # turns on the spot)
PIVOT_DS = (R + cfg.BALL_RADIUS, 9.0, 6.0, 3.0)
PIVOT_LEAD = math.radians(15)   # how far ahead of the robot heading the position target is put on the circle
PIVOT_SPD = 0.4
PIVOT_TURN_MAX = cfg.DRIBBLE_TURN_MAX
PIVOT_CLEAR = 2.0           # cm the robot keeps off opponents while swinging
PIVOT_EDGE = cfg.LDR_RING_RADIUS + 2.0     # cm the robot centre keeps inside the inner edge of the white line
PIVOT_X_MAX = field.PLAY_W / 2 - field.LINE_W - PIVOT_EDGE
PIVOT_Y_MAX = field.ATTACK_GOAL_Y - PIVOT_EDGE
PIVOT_CHECK_STEP = math.radians(10)
TURN_ROOM_X = field.PLAY_W / 2 - R - 2 * cfg.BALL_RADIUS - 4.0     # robot centre limits where a turn on the spot keeps
TURN_ROOM_Y = field.PLAY_L / 2 - R - 2 * cfg.BALL_RADIUS - 4.0     # the held ball inside the outer edge of the lines
TURN_AWAY = True            # ball caught while facing our own goal: turn on the spot toward the nearer side line, then
                            # to their goal, before carrying
TURN_AWAY_SPEED = 0.4
TURN_AWAY_DONE = math.radians(30)
TURN_AWAY_SIDE_FY = -0.3    # facing further back than this (forward y) = facing our own goal: face the side line first
RESTART_SCREEN = True
SCREEN_TIME = 3.0
SCREEN_OPP = 60.0
RESTART_CATCH = True
CATCH_RESTART_TIME = 1.5
CATCH_RESTART_OPP = 70.0
RESTART_SPOT_R = 8.0


CHASE_SLOW_DIST = 25.0      # cm from the ball where the striker slows down to catch it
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


def no_contact(me, target, opponents, gap):
    """target moved so the robot does not drive toward an opponent partly in its own penalty area that is within
    gap (cm) of it."""
    v = [target[0] - me[0], target[1] - me[1]]
    for o in opponents:
        d = dist(o, me)
        partly_in = (abs(o[0]) <= field.PENALTY_W / 2 + R and o[1] >= field.ATTACK_GOAL_Y - field.PENALTY_D - R)
        if not partly_in or not 1e-6 < d < 2 * R + gap:
            continue
        n = ((o[0] - me[0]) / d, (o[1] - me[1]) / d)
        toward = v[0] * n[0] + v[1] * n[1]
        if toward > 0:
            v = [v[0] - toward * n[0], v[1] - toward * n[1]]
    return [me[0] + v[0], me[1] + v[1]]


def choose_pivot(me, compass, aim, opponents, ds, way=None):
    """How to swing the robot from heading compass to face aim with the ball held: (point, d, way). way 1 turns
    anticlockwise, -1 clockwise, None = the shorter way that fits. It turns round point, d cm ahead of the robot
    centre, the first of ds (largest first) for which the robot centre stays within PIVOT_X_MAX / PIVOT_Y_MAX and
    PIVOT_CLEAR off opponents and the ball stays in the play area all the way round. d 0 is turning on the spot; None
    if even that would take the ball out (then it first moves to within TURN_ROOM_X / TURN_ROOM_Y)."""
    for d in list(ds) + [0.0]:
        p = (me[0] - math.sin(compass) * d, me[1] + math.cos(compass) * d)
        end = heading_for((aim[0] - p[0], aim[1] - p[1]))
        sweeps = [((w * (end - compass)) % (2 * math.pi), w) for w in ((1.0, -1.0) if way is None else (way,))]
        for sweep, w in sorted(sweeps):
            if swing_fits(p, d, compass, w * sweep, opponents):
                return p, d, w
    return None


def swing_fits(p, d, compass, sweep, opponents):
    """True if swinging by sweep (signed) round p, d ahead of the robot centre, keeps robot and held ball in."""
    ball_d = R + cfg.BALL_RADIUS
    steps = int(abs(sweep) / PIVOT_CHECK_STEP) + 1
    for k in range(steps + 1):
        h = compass + sweep * k / steps
        f = (-math.sin(h), math.cos(h))
        c = (p[0] - f[0] * d, p[1] - f[1] * d)
        b = (p[0] + f[0] * (ball_d - d), p[1] + f[1] * (ball_d - d))
        if d and (abs(c[0]) > PIVOT_X_MAX or abs(c[1]) > PIVOT_Y_MAX
                  or any(dist(c, o) < 2 * R + PIVOT_CLEAR for o in opponents)):
            return False
        if not field.inside_play_area(b[0], b[1], cfg.BALL_RADIUS + BALL_IN_MARGIN / 2):
            return False
    return True


def held_in(me, target, compass, heading, opponents, gap):
    """target pulled back toward me along the line from me until the robot centre is within FIELD_MARGIN of the field
    edge and the held ball stays in (keep_ball_in) at heading compass and, unless None, at heading. If me itself is
    outside those limits: the nearest point within them, made no_contact; me (stand still) if that moves further
    outside."""
    def limit(p):
        p = keep_ball_in(clamp_in_field(p, FIELD_MARGIN), compass)
        return p if heading is None else keep_ball_in(p, heading)

    def within(p):
        return dist(limit(p), p) < 0.5

    if within(target):
        return target
    if not within(me):
        inward = no_contact(me, limit(target), opponents, gap)
        return inward if dist(limit(inward), inward) < dist(limit(me), me) else list(me)
    lo, hi = 0.0, 1.0
    for _ in range(10):
        mid = (lo + hi) / 2
        if within([me[0] + (target[0] - me[0]) * mid, me[1] + (target[1] - me[1]) * mid]):
            lo = mid
        else:
            hi = mid
    return [me[0] + (target[0] - me[0]) * lo, me[1] + (target[1] - me[1]) * lo]

def keep_ball_in(target, compass):
    """target moved so that the held ball (R + ball radius ahead at heading compass) stays BALL_IN_MARGIN inside the
    outer edge of the white lines; across the goal mouth the base line does not count."""
    ahead = R + cfg.BALL_RADIUS
    fx, fy = -math.sin(compass) * ahead, math.cos(compass) * ahead
    bx = field.PLAY_W / 2 - cfg.BALL_RADIUS - BALL_IN_MARGIN
    by = field.PLAY_L / 2 - cfg.BALL_RADIUS - BALL_IN_MARGIN
    x = max(-bx - fx, min(bx - fx, target[0]))
    y = target[1]
    if abs(x + fx) > field.GOAL_W / 2 - cfg.BALL_RADIUS:
        y = max(-by - fy, min(by - fy, y))
    return [x, y]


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


def keep_out_of_box(target):
    front = field.OWN_GOAL_Y + field.PENALTY_D + BOX_KEEP
    if abs(target[0]) < field.PENALTY_W / 2 + BOX_KEEP and target[1] < front:
        return [target[0], front]
    return target


class StrikerStrategy:

    def __init__(self):
        self.fallback = StrikerFallback()
        self.rough = RoughFrame()
        self.avoid = Avoider()
        self.kick = False
        self.speed = {}
        self.chasing = True
        self.botstate = 0
        self.phase = ""
        self.command = 0
        self.possession = None
        self.facing_since = None
        self.out_at = None
        self.base_since = None
        self.base_side = 1.0
        self.base_stage = None
        self.contact_gap = NO_CONTACT_GAP
        self.pivot = None
        self.last_ball = None
        self.ka_dir = None
        self.ka_back = False
        self.turn_away_side = None
        self.carry_started = False
        self.mate_mem = MateMemory()

    def reset(self):
        self.fallback.reset()
        self.rough.reset()
        self.last_ball = None
        self.facing_since = None

    def update(self, world, compass, mate, line_touches):
        mate = self.mate_mem(mate)
        view = None if world.pose is not None and world.pose.confident else self.rough.view(world, mate)
        out = self._update(view or world, compass, mate, line_touches)
        self.kick = self.kick and ball_at_kicker(world)
        if view is not None:
            self.phase = "rough " + self.phase
        return out

    def _update(self, world, compass, mate, line_touches):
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
            went_out = going_out(ball, world.ball_vel)
            remembered = restart_spot(ball) if went_out else ball
            self.last_ball = (remembered, time.monotonic(), went_out)
        centres = obstacle_centres(me, world.obstacles_field)
        goalie_on = mate_active(mate)
        self.speed = {}

        gone_out = ball is not None and not field.inside_play_area(ball[0], ball[1], -cfg.BALL_RADIUS - 3.0)
        spot_obstacles = []       # above the halfway line: go round the spot where the ball will be put
        if me[1] > 0:
            put_at = ball if ball is not None else self.last_ball[0] if self.last_ball is not None else (0.0, 0.0)
            spot_obstacles = [restart_spot(put_at)]
        if ball is None or gone_out:
            if self.last_ball is not None and self.last_ball[2]:
                self.out_at = time.monotonic()
            self.chasing = False
            dribbler = False
            if ball is not None:
                spot = restart_spot(ball)
                wait = clamp_in_field([spot[0], spot[1] - NEUTRAL_WAIT], R)
                target = self.avoid(me, wait, centres + spot_obstacles)
                heading = 0.0
                if dist(me, wait) > RESTART_FAST_DIST:
                    self.speed = {"spd_multi": 1.0}
                self.botstate, self.phase = 5, "ball out"
            else:
                target, heading = self.no_ball(world, me, centres + spot_obstacles, goalie_on)
        else:
            target, heading, dribbler = self.attack(world, compass, me, ball)
            self.chasing = True
            self.botstate = 1 if world.ball_in_capture else 2
            target = clamp_in_field(target, FIELD_MARGIN)
            if NO_CONTACT:
                target = no_contact(me, target, world.opponents, self.contact_gap)
            if world.ball_in_capture:      # no_contact can slide the target outward
                target = held_in(me, target, compass, None if self.phase == "baseline pivot" else heading,
                                 world.opponents if NO_CONTACT else [], self.contact_gap)

        if goalie_on:
            target = keep_out_of_box(target)
        return rel(target, pose), heading, dribbler

    def no_ball(self, world, me, centres, goalie_on):
        heading = 0.0
        if not goalie_on:
            self.botstate, self.phase = 3, "defend"
            return [0.0, field.OWN_GOAL_Y + GUARD_RADIUS + 10], heading
        self.botstate = 0
        lb = self.last_ball
        now = time.monotonic()
        if lb is not None and lb[2] and now - lb[1] < RESTART_WAIT:
            spot = lb[0]
            x = spot[0]
            target = self.avoid(me, [x, spot[1] - NEUTRAL_WAIT], centres)
            self.phase = "restart"
            if dist(me, (x, spot[1] - NEUTRAL_WAIT)) > RESTART_FAST_DIST:
                self.speed = {"spd_multi": 1.0}
            their_keeper_home = any(dist(o, (0.0, field.ATTACK_GOAL_Y)) < 30 for o in world.opponents)
            if their_keeper_home:
                far = (-math.copysign(field.GOAL_W / 2 - 8.0, spot[0] or 1.0), field.ATTACK_GOAL_Y)
                heading = heading_for((far[0] - spot[0], far[1] - spot[1]))
        else:
            spot = restart_spot(lb[0]) if lb is not None else (0.0, 0.0)
            target = self.avoid(me, [spot[0], spot[1] - NEUTRAL_WAIT], centres)
            self.phase = "wait"
            if dist(me, WAIT_POS) > 30:
                self.speed = {"spd_min": 0.6}
        return target, heading

    def restart_ball(self, ball, within):
        if self.out_at is None:
            return False
        recently_out = time.monotonic() - self.out_at < within
        on_a_spot = min(dist(ball, spot) for spot in field.NEUTRAL_SPOTS) < RESTART_SPOT_R
        return recently_out and on_a_spot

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

    def baseline(self, world, compass, me, ball, centres, now):
        """Base line move, in stages: go to the corner of their base line on our side (facing the most open point of
        their goal and kicking whenever the shot is open, then facing the side wall once near the corner), back along
        the base line toward their goal until the ball has an open shot (ball_shot) or the robot is level with their
        goal, then swing the robot round to face the most open point of their goal with the ball held (choose_pivot),
        anticlockwise at the right (x > 0) corner and clockwise at the left one, and kick once the shot is open. None once it has taken BASELINE_MAX_TIME."""
        if self.base_since is None:
            self.base_since = now
            self.base_side = math.copysign(1.0, me[0] or 1.0)
            self.base_stage = "go"
        elif now - self.base_since > BASELINE_MAX_TIME:
            self.base_since = 0
            return None
        self.contact_gap = BASELINE_GAP
        side = self.base_side
        corner = (side * BASELINE_X, BASELINE_Y)
        wall = heading_for((side, 0.0))
        if self.base_stage == "go":
            if dist(me, corner) < BASELINE_REACHED:
                self.base_stage = "back"
            else:
                near = dist(me, corner) < BASELINE_WALL_TURN
                aim, _ = best_aim(me, centres)
                heading = wall if near else heading_for((aim[0] - me[0], aim[1] - me[1]))
                if not near and clear_shot(compass, me, centres, OPEN_SHOT_RANGE):
                    self.kick = True
                slow = max(BASELINE_SLOW_MIN, min(1.0, dist(me, corner) / BASELINE_SLOW))
                self.speed = {"spd_multi": BASELINE_SPD * slow}
                self.phase = "baseline go"
                return corner, heading, True
        if self.base_stage == "back":
            aim = self.ball_shot(ball, centres)
            if aim is None and side * me[0] >= field.GOAL_W / 2:
                self.speed = {"spd_multi": BASELINE_BACK_SPD}
                self.phase = "baseline back"
                return [me[0] - side * 40, BASELINE_Y], wall, True
            self.base_stage, self.pivot = "turn", None
        if shot_open(compass, me, centres, OPEN_SHOT_RANGE):
            self.kick = True
        if self.pivot is None:
            shot = self.ball_shot(ball, centres) or best_aim(ball, centres)[0]
            self.pivot = choose_pivot(me, compass, shot, world.opponents, PIVOT_DS if PIVOT else (), side)
        if self.pivot is None:
            self.speed = {"spd_multi": BASELINE_BACK_SPD}
            self.phase = "baseline make room"
            return [max(-TURN_ROOM_X, min(TURN_ROOM_X, me[0])), min(TURN_ROOM_Y, me[1])], compass, True
        p, d, way = self.pivot
        aim, _ = best_aim(p, centres)
        error = angle_diff(heading_for((aim[0] - p[0], aim[1] - p[1])), compass)
        if way * error < 0 and abs(error) > PIVOT_LEAD:
            error += way * 2 * math.pi
        h = compass + math.copysign(min(abs(error), PIVOT_LEAD), error)
        self.speed = {"spd_multi": PIVOT_SPD, "turn_max": PIVOT_TURN_MAX}
        self.phase = "baseline pivot" if d else "baseline turn"
        target = [p[0] + math.sin(h) * d, p[1] - math.cos(h) * d]
        return target, compass + math.copysign(min(abs(error), math.radians(170)), error), True

    @staticmethod
    def ball_shot(ball, centres):
        """The most open point of their goal from the ball if it clears robots by over BASELINE_SHOT_ROOM and the line
        to it is steep enough for shot_open, else None."""
        aim, room = best_aim(ball, centres, OPEN_SHOT_RANGE)
        u = unit((aim[0] - ball[0], aim[1] - ball[1]))
        return aim if room > BASELINE_SHOT_ROOM and u[1] > BASELINE_MIN_FY else None

    def attack(self, world, compass, me, ball):
        goal = (0.0, field.ATTACK_GOAL_Y)
        self.contact_gap = NO_CONTACT_GAP
        if not world.ball_in_capture:
            return self._go_for_ball(world, me, ball)
        return self._carry_ball(world, compass, me, ball, goal)

    def _orbit_restart_ball(self, me, ball, side, phase):
        gap = R + cfg.BALL_RADIUS + 8.0
        if me[1] > ball[1] - gap * 0.5:
            target = [ball[0] + side * gap, ball[1] - gap * 0.5]
        else:
            target = [ball[0], ball[1] - gap]
        self.speed = {"spd_multi": 1.0}
        self.phase = phase
        return around_ball(me, target, ball), 0.0, False

    def _go_for_ball(self, world, me, ball):
        self.facing_since = None
        self.base_since = None
        self.turn_away_side = None
        self.carry_started = False
        target, heading, dribbler, spd = chase(me, ball)
        behind_ball = me[1] > ball[1] - 5.0
        nearest = min(world.opponents, key=lambda o: dist(o, ball), default=None)
        if (RESTART_SCREEN and behind_ball and nearest is not None and dist(nearest, ball) < SCREEN_OPP
                and self.restart_ball(ball, SCREEN_TIME)):
            side = math.copysign(1.0, (nearest[0] - ball[0]) or (me[0] - ball[0]) or 1.0)
            return self._orbit_restart_ball(me, ball, side, "screen")
        they_are_coming = any(dist(o, ball) < CATCH_RESTART_OPP for o in world.opponents)
        if RESTART_CATCH and self.restart_ball(ball, CATCH_RESTART_TIME) and behind_ball and they_are_coming:
            side = math.copysign(1.0, (me[0] - ball[0]) or 1.0)
            return self._orbit_restart_ball(me, ball, side, "restart orbit")
        self.phase = "chase"
        self.speed = {"spd_multi": spd}
        return target, heading, dribbler

    def _slip_past(self, compass, me, blocker, heading):
        fwd = (-math.sin(compass), math.cos(compass))
        cross = (blocker[0] - me[0]) * fwd[1] - (blocker[1] - me[1]) * fwd[0]
        side = 1.0 if cross < 0 else -1.0
        sideways = (fwd[1] * side, -fwd[0] * side)
        self.speed = {"spd_multi": 1.0}
        self.phase = "slip past"
        target = [me[0] + sideways[0] * SLIP_SIDE + fwd[0] * SLIP_FORWARD,
                  me[1] + sideways[1] * SLIP_SIDE + fwd[1] * SLIP_FORWARD]
        return target, heading, True

    def _kick_when_lined_up(self, compass, me, goal, heading, now):
        if abs(angle_diff(heading, compass)) >= CARRY_FACING:
            self.facing_since = None
            return
        if not self.facing_since:
            self.facing_since = now
        if now - self.facing_since > CARRY_KICK_HOLD and dist(me, goal) < CARRY_KICK_RANGE:
            self.kick = True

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

    def _carry_ball(self, world, compass, me, ball, goal):
        heading = heading_for((goal[0] - me[0], goal[1] - me[1]))
        fwd = (-math.sin(compass), math.cos(compass))
        if TURN_AWAY and not keep_away.KEEP_AWAY and not self.carry_started and fwd[1] < TURN_AWAY_SIDE_FY:
            self.turn_away_side = math.copysign(1.0, me[0] or 1.0)
        self.carry_started = True
        if self.turn_away_side is not None:
            if abs(angle_diff(heading, compass)) > TURN_AWAY_DONE:
                face = heading_for((self.turn_away_side, 0.0)) if fwd[1] < TURN_AWAY_SIDE_FY else heading
                self.speed = {"spd_multi": TURN_AWAY_SPEED}
                self.phase = "turn away"
                return [me[0], me[1]], face, True
            self.turn_away_side = None
        now = time.monotonic()
        centres = self.box_centres(world, me)
        if BASELINE and not keep_away.KEEP_AWAY and self.base_since:
            out = self.baseline(world, compass, me, ball, centres, now)
            if out is not None:
                return out
        blocker = head_on(me, compass, self.box_opponents(world, me))
        if blocker is not None:
            return self._slip_past(compass, me, blocker, heading)
        if keep_away.KEEP_AWAY:
            return self._keep_away(world, compass, me, goal)

        if BASELINE and self.base_since is None:
            out = self.baseline(world, compass, me, ball, centres, now)
            if out is not None:
                return out
        pairs = [(o, v) for o, v in zip(world.opponents, world.opponent_vel)
                 if not self.in_their_box(me) or self.in_their_box(o)]
        opps, vels = [o for o, _ in pairs], [v for _, v in pairs]
        u = carry_dir(me, goal, opps, vels)
        carry_heading = heading_for(u)
        self.speed = {"spd_multi": 1.0}
        self.phase = "carry"
        if charged(me, opps, vels) and clear_shot(compass, me, centres, OPEN_SHOT_RANGE):
            self.kick = True
        self._kick_when_lined_up(compass, me, goal, heading, now)
        return [me[0] + u[0] * 40, me[1] + u[1] * 40], carry_heading, True

