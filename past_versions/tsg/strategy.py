"""Simulator opponent "tsg": team TS's striker with our own international goalie. International field only:

    python sim_int.py --opp tsg

Goalie: goalie_int.py, an exact copy of our strategy_int.py. To update it: cp strategy_int.py past_versions/tsg/goalie_int.py
(when our striker is off the field, the goalie attacks with our striker's code, as our real one does).

Striker: rewritten for our coordinates and motion from team TS's code (github.com/Serpyne/Nationals, branch "latest",
src/robot.py + src/config/config.json, 2025 Australian Open champions), not a copy of it. Its states:
  Chasing    face up the field (or the ball when it is close and in front), drive round behind the ball on their curve
  Shooting   ball held 75 ms: turn to the goal, drive at it until 70 cm away, kick once facing it within 13 degrees
  Stalled    ball in front and a robot right behind it: full speed forward
  Defending  our goalie is on the ball and it is far: drop back between the ball and our goal for 1.25 s
  Blind      ball not seen for 0.2 s: back to the middle, 62 cm in front of our goal
"""
import math
import time

import field

if not hasattr(field, "penalty_depth"):
    raise SystemExit("the tsg opponent only plays on the international field: python sim_int.py --opp tsg")

import robot_config as cfg  # noqa: E402
from goalie_int import (GoalieStrategy, R, clamp_in_field, dist, heading_for, mate_active, possession,  # noqa: E402,F401
                        rel)
from strategy_fallback import RoughFrame, StrikerFallback  # noqa: E402

# ---- TS's own numbers (cm, degrees, seconds)
ANGLE_POLY = (3.76559, -0.0628893, 0.00113313, -1.37713e-05, 8.38426e-08, -1.87138e-10)   # x, x^2 .. x^6
FORWARD_DAMPING, SIDE_DAMPING = 0.1, 0.35
BACKING = 62.0              # in front of our goal when Defending / Blind
BLIND_TIME = 0.2
FRONT_ANGLE, FRONT_DIST = 24.0, 16.5     # ball in here = at the front
HOLD_TIME, HOLD_MAX = 0.075, 0.5
DRIBBLE_ANGLE, DRIBBLE_DIST = 45.0, 33.0
SHOOT_RANGE = 70.0
KICK_ANGLE = 13.0
STALL_DIST = 16.5           # a robot's edge this close in the ball's direction
DEFEND_BALL = 50.0
DEFEND_TIME = 1.25          # their 50 camera frames at 40 fps
LEAVE_AHEAD, LEAVE_ANGLE = 28.0, 80.0
STUCK_ANGLE, STUCK_TIME = 120.0, 2.75    # ball behind us this long: go round the other way (their 110 frames)

OOB_DIST = 30.0             # this close to a white line they stop driving outwards

# ---- ours
OOB_SLOW = 0.4              # speed while sliding along a line (theirs also backs off it, which leaves balls there alone)
CATCH_MULTI = 0.6           # speed with the ball about to touch: faster than this the simulated dribbler bounces it off


def norm(a):
    return (a + 180.0) % 360.0 - 180.0


def ramp(x, a, b):
    return min(1.0, max(0.0, (x - a) / (b - a)))


def turn_part(a, b, t):
    return norm(a + norm(b - a) * t)


def drive_angle(a, d):
    """Their curve round the ball: ball angle a (0 = up the field) and distance d -> angle to drive at."""
    poly = sum(c * abs(a) ** (i + 1) for i, c in enumerate(ANGLE_POLY))
    out = turn_part(a, math.copysign(poly, a), ramp(d, 90, 20))

    def soften(x):
        return x * (1 - 1 / (1 + abs(x / 76.0) ** 3))
    return turn_part(out, 180.0 * soften(out) / soften(180.0), ramp(d, 50, 20))


def drive_speed(a, d):
    """Their speed for the ball at angle a, distance d: slower near the ball, full speed when it is behind."""
    s = 0.8 + 0.2 * ramp(d, 30, 45)
    return 1.0 + (s - 1.0) * (0.5 + 0.5 * math.cos(math.radians(a)))


def speed_bias(a, d):
    s = ((1 - FORWARD_DAMPING / (1 + (0.02 * a) ** 4))
         * (1 - 0.5 * SIDE_DAMPING * (1 - math.cos(math.radians(2 * a)))))
    return s + (1 - s) * ramp(d, 25, 50)


class StrikerStrategy:
    def __init__(self):
        self.fallback = StrikerFallback()
        self.rough = RoughFrame()
        self.kick = False
        self.speed = {}
        self.chasing = False
        self.botstate = 0
        self.phase = ""
        self.command = 0
        self.possession = None
        self.reset()

    def reset(self):
        self.fallback.reset()
        self.rough.reset()
        self.state = "Chasing"
        self.last_t = self.since = time.monotonic()
        self.held = self.behind = 0.0
        self.last_ball, self.seen_at = None, -1e9

    def set_state(self, state, now):
        if state != self.state:
            self.state, self.since = state, now

    def update(self, world, compass, mate, line_touches):
        self.kick = False
        self.speed = {}
        rough = ""
        if world.pose is None or not world.pose.confident:
            view = self.rough.view(world, mate)
            if view is None:
                out = self.fallback.update(world, compass, mate.get("bot active") if mate else None, line_touches)
                self.speed, self.phase = self.fallback.speed, "fallback"
                self.kick = getattr(self.fallback, "kick", False)
                self.botstate = 10 + self.fallback.botstate
                self.chasing = self.fallback.botstate in (1, 2)
                return out
            world, rough = view, "rough "
        self.possession = possession(world, mate)
        now = time.monotonic()
        dt, self.last_t = min(now - self.last_t, 0.1), now
        me = (world.pose.x, world.pose.y)
        if world.ball_field is not None:
            self.last_ball, self.seen_at = world.ball_field, now
        ball = self.last_ball if now - self.seen_at <= BLIND_TIME else None
        if ball is None:
            self.set_state("Blind", now)
            self.held = self.behind = 0.0
            target, heading, dribbler = [0.0, field.OWN_GOAL_Y + BACKING], 0.0, False
        else:
            target, heading, dribbler = self.play(world, compass, mate, me, ball, now, dt)
        self.chasing = self.state in ("Chasing", "Shooting", "Stalled")
        self.botstate = {"Shooting": 1, "Stalled": 1, "Chasing": 2, "Defending": 3}.get(self.state, 0)
        self.phase = rough + self.state
        return rel(clamp_in_field(self.off_the_lines(me, target), -cfg.MAX_OUT), world.pose), heading, dribbler

    def off_the_lines(self, me, target):
        """Near a line the outward part of the drive is dropped, so the robot slides along it, slower."""
        d = [target[0] - me[0], target[1] - me[1]]
        near = False
        for i, half in ((0, field.PLAY_W / 2), (1, field.PLAY_L / 2)):
            if abs(me[i]) > half - OOB_DIST and d[i] * me[i] > 0 and (i == 0 or abs(me[0]) > field.GOAL_W / 2):
                d[i], near = 0.0, True
        if near and self.speed:
            self.speed["spd_multi"] *= OOB_SLOW
        return [me[0] + d[0], me[1] + d[1]]

    def next_state(self, world, compass, mate, me, ball, a, ra, d, now):
        face = -math.degrees(compass)
        stalled = (abs(ra) <= 30 and abs(norm(face)) <= 45
                   and any(dist(o, me) - R < STALL_DIST
                           and abs(norm(math.degrees(math.atan2(o[0] - me[0], o[1] - me[1])) - face - ra)) < 30
                           for o in world.opponents))
        mate_on_it = mate_active(mate) and mate.get("chasing") and d > DEFEND_BALL
        if stalled:
            self.set_state("Stalled", now)
        elif self.state in ("Stalled", "Blind"):
            self.set_state("Chasing", now)
        if self.state == "Defending":
            ahead = abs(ball[1] - me[1])
            if (now - self.since > DEFEND_TIME or not mate_active(mate) or ahead <= LEAVE_AHEAD
                    or abs(a) > LEAVE_ANGLE):
                self.set_state("Chasing", now)
        elif self.state == "Chasing":
            if self.held >= HOLD_TIME:
                self.set_state("Shooting", now)
            elif mate_on_it:
                self.set_state("Defending", now)
        elif self.state == "Shooting" and self.held <= 0.005:
            self.set_state("Chasing", now)

    def play(self, world, compass, mate, me, ball, now, dt):
        d = dist(me, ball)
        a = math.degrees(math.atan2(ball[0] - me[0], ball[1] - me[1]))     # 0 = up the field, + = right
        ra = norm(a + math.degrees(compass))                               # the same seen from the robot
        at_front = abs(ra) <= FRONT_ANGLE and d <= FRONT_DIST
        self.held = min(HOLD_MAX, self.held + dt) if at_front else max(0.0, self.held - dt)
        self.next_state(world, compass, mate, me, ball, a, ra, d, now)
        self.behind = self.behind + dt if self.state == "Chasing" and abs(a) >= STUCK_ANGLE else 0.0
        dribbler = abs(ra) <= DRIBBLE_ANGLE and d <= DRIBBLE_DIST

        def ahead(angle):
            return [me[0] + 40 * math.sin(math.radians(angle)), me[1] + 40 * math.cos(math.radians(angle))]

        if self.state == "Shooting":
            goal = (min(max(me[0], -field.GOAL_W / 2), field.GOAL_W / 2), field.ATTACK_GOAL_Y)
            heading = heading_for((-me[0], field.ATTACK_GOAL_Y - me[1]))
            if dist(me, goal) > SHOOT_RANGE:
                self.speed = {"spd_multi": 0.8}
                return ahead(-math.degrees(heading)), heading, True
            error = abs(norm(math.degrees(heading - compass)))
            self.kick = error <= KICK_ANGLE
            self.speed = {"spd_multi": 0.8 if self.kick else 0.3}          # they lunge forward as they kick
            return ahead(-math.degrees(compass)), heading, True
        if self.state == "Stalled":
            self.speed = {"spd_multi": 1.0}
            return ahead(a - ra / 2), 0.0, dribbler
        if self.state == "Defending":
            goal_y = field.OWN_GOAL_Y
            x = ball[0] * min(1.0, BACKING / max(ball[1] - goal_y, 1.0))
            target = [x, goal_y + BACKING]
            self.speed = {"spd_multi": min(1.0, max(0.1, dist(me, target) / 20.0))}
            return target, 0.0, dribbler

        if abs(compass) > math.pi / 2:                  # facing our own goal
            if abs(ra) > 90:
                return list(me), 0.0, dribbler
            self.speed = {"spd_multi": 0.23 + 0.77 * ramp(d, 32, 45)}
            return ahead(a), math.radians(-a), dribbler
        heading = 0.0
        if d <= 55 and abs(a) <= 60:
            heading = math.radians(-a) * (1 - ramp(d, 22, 50) * max(0.0, 1 - 1.5 * abs(a) / 90))
        angle, speed = drive_angle(a, d), drive_speed(a, d)
        if self.behind > STUCK_TIME:
            angle, speed = -math.copysign(abs(angle), me[0]), speed * 0.67
        else:
            speed *= speed_bias(angle, d)
        if d < 25 and abs(ra) <= DRIBBLE_ANGLE:
            speed *= CATCH_MULTI
        self.speed = {"spd_multi": speed}
        return ahead(angle), heading, dribbler
