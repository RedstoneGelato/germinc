"""Striker for a robot without a dribbler on the RCJA field.
Plays like strategy.StrikerStrategy, but never holds the ball: it drives to the spot behind the ball on the line
from the attack goal through the ball (goal -> ball -> robot), then pushes the ball along that line into the goal.
main_attack.py uses it when robot_config.AttackRobot.NO_DRIBBLER_STRATEGY is True."""
import math

import field
import robot_config as cfg
from strategy import (ALIGN_TOL, ALIGN_TOL_PER_CM, BEHIND_DIST, FIELD_MARGIN, PUSH_DIST, PUSH_MULTI, RACE_MARGIN, R,
                      StrikerStrategy, around_ball, best_aim, clamp_in_field, dist, heading_for, lead_ball, shot_open,
                      unit)

# ---- TUNE (cm)
AIM_AT_GAP = False           # True = push toward the open part of the goal, False = always the goal centre
KICK_RANGE = 75.0           # kick only when the open shot is shorter than this
PUSH_SPD = 1.0              # speed while pushing the ball, when no opponent is racing for it
BEHIND_CLEAR = R + cfg.BALL_RADIUS + 6.0   # gap kept from the ball while going round it
KEEP_PUSH_TOL = 2.0         # once pushing, keep pushing until this many times further off the line
LINE_UP_SLOW = 40.0         # cm from the spot behind the ball where lining up starts to slow down
LINE_UP_SPD_MIN = 0.4       # slowest lining-up speed, right at the spot
FUNNEL = 1.0                # the spot behind the ball moves this many cm further back per cm the robot is off the line
FUNNEL_MAX = 30.0
MAX_ACCEL = 10.0            # biggest wheel speed change per second (x BASE_SPEED): lower = smoother, slower to react
SPOT_REACHED = 8.0          # cm from the reachable spot behind a ball near the line that counts as there
FACE_MAX = math.radians(40) # most the robot turns away from facing their goal; it pushes along the line either way


def inside(p):
    """True when the robot can stand at p: inside the field by FIELD_MARGIN, where strategy.py clamps targets to."""
    return field.inside_play_area(p[0], p[1], FIELD_MARGIN)


def push_aim(ball, goal):
    """Where to push the ball: goal, or the first other aim whose spot behind the ball the robot can reach."""
    y = field.ATTACK_GOAL_Y
    for aim in (goal, (ball[0] * 0.5, y), (0.0, y), (ball[0], ball[1] + 100.0), (0.0, 0.0)):
        u = unit((aim[0] - ball[0], aim[1] - ball[1]))
        if inside((ball[0] - u[0] * BEHIND_DIST, ball[1] - u[1] * BEHIND_DIST)):
            return aim
    return goal


def get_behind(me, ball, aim, pushing=False):
    """Target, heading and phase: "push" when on the line aim -> ball behind the ball, else "get behind".
    pushing = it was already pushing: the line it must stay on is KEEP_PUSH_TOL times wider."""
    u = unit((aim[0] - ball[0], aim[1] - ball[1]))
    rx, ry = me[0] - ball[0], me[1] - ball[1]
    along = rx * u[0] + ry * u[1]
    perp = -rx * u[1] + ry * u[0]
    heading = max(-FACE_MAX, min(FACE_MAX, heading_for(u)))
    tol = (ALIGN_TOL + ALIGN_TOL_PER_CM * (-along)) * (KEEP_PUSH_TOL if pushing else 1.0)
    if along < -R * (0.3 if pushing else 0.6) and abs(perp) <= tol:
        return [ball[0] + u[0] * PUSH_DIST, ball[1] + u[1] * PUSH_DIST], heading, "push"
    back = BEHIND_DIST + min(FUNNEL * abs(perp), FUNNEL_MAX)
    while back > BEHIND_DIST and not inside((ball[0] - u[0] * back, ball[1] - u[1] * back)):
        back = max(BEHIND_DIST, back - 5.0)
    spot = [ball[0] - u[0] * back, ball[1] - u[1] * back]
    behind = clamp_in_field(spot)
    if not inside(spot) and along < -R * 0.3:
        # ball too near the line to get right behind it: push through it from the nearest spot the robot can reach
        if dist(me, behind) < SPOT_REACHED or (pushing and dist(me, ball) < back + 10.0):
            v = unit((ball[0] - me[0], ball[1] - me[1]))
            face = max(-FACE_MAX, min(FACE_MAX, heading_for(v)))
            return [ball[0] + v[0] * PUSH_DIST, ball[1] + v[1] * PUSH_DIST], face, "push"
    if along > -R * 0.6 and dist(me, ball) < BEHIND_CLEAR:
        side = 1.0 if perp >= 0 else -1.0
        for s in (side, -side):
            step = [me[0] - u[1] * s * 20.0 - u[0] * 10.0, me[1] + u[0] * s * 20.0 - u[1] * 10.0]
            if inside(step):
                break
        return clamp_in_field(step), heading, "get behind"
    return around_ball(me, behind, ball), heading, "get behind"


class NoDribblerStriker(StrikerStrategy):

    def update(self, world, compass, mate, line_touches):
        out = super().update(world, compass, mate, line_touches)
        self.speed = {**self.speed, "max_accel": MAX_ACCEL}
        return out

    def attack(self, world, compass, me, ball):
        was_pushing = self.phase == "push"
        target, heading, _ = self._go_for_ball(world, me, ball)
        if self.phase in ("screen", "restart orbit"):
            return target, heading, False

        centres = self.box_centres(world, me)
        b = lead_ball(me, ball, world.ball_vel)
        goal = best_aim(b, centres)[0] if AIM_AT_GAP else (0.0, field.ATTACK_GOAL_Y)
        target, heading, self.phase = get_behind(me, b, push_aim(b, goal), was_pushing)
        if self.phase == "push":
            race = any(dist(c, ball) < dist(me, ball) + RACE_MARGIN for c in centres)
            self.speed = {"spd_multi": PUSH_MULTI if race else PUSH_SPD}
            nav = b
        else:
            self.speed = {"spd_multi": min(1.0, LINE_UP_SPD_MIN + dist(me, target) / LINE_UP_SLOW)}
            nav = target
        wp = self.avoid(me, nav, centres, ignore_near=b)
        if wp is not nav:
            target = wp

        if world.ball_in_capture and shot_open(compass, me, centres, KICK_RANGE):
            self.kick = True
        return target, heading, False
