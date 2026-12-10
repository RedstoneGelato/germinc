"""Striker for a robot without a dribbler on the RCJA field.
Plays like strategy.StrikerStrategy, but never holds the ball: it drives to the spot behind the ball on the line
from the attack goal through the ball (goal -> ball -> robot), then pushes the ball along that line into the goal.
main_attack.py uses it when robot_config.AttackRobot.NO_DRIBBLER_STRATEGY is True."""
import field
import robot_config as cfg
from strategy import (ALIGN_TOL, ALIGN_TOL_PER_CM, BEHIND_DIST, OUT_MARGIN, PUSH_DIST, PUSH_MULTI, RACE_MARGIN, R,
                      StrikerStrategy, around_ball, best_aim, choose_push_aim, clamp_in_field, dist, heading_for,
                      lead_ball, shot_open, unit)

# ---- TUNE (cm)
AIM_AT_GAP = False          # True = push toward the open part of the goal, False = always the goal centre
KICK_RANGE = 75.0           # kick only when the open shot is shorter than this
PUSH_SPD = 1.0              # speed while pushing the ball, when no opponent is racing for it
BEHIND_CLEAR = R + cfg.BALL_RADIUS + 6.0   # gap kept from the ball while going round it
KEEP_PUSH_TOL = 2.0         # once pushing, keep pushing until this many times further off the line
LINE_UP_SLOW = 40.0         # cm from the spot behind the ball where lining up starts to slow down
LINE_UP_SPD_MIN = 0.4       # slowest lining-up speed, right at the spot
FUNNEL = 1.0                # the spot behind the ball moves this many cm further back per cm the robot is off the line
FUNNEL_MAX = 30.0
MAX_ACCEL = 3.0             # biggest wheel speed change per second (x BASE_SPEED): lower = smoother, slower to react


def get_behind(me, ball, aim, pushing=False):
    """Target, heading and phase: "push" when on the line aim -> ball behind the ball, else "get behind".
    pushing = it was already pushing: the line it must stay on is KEEP_PUSH_TOL times wider."""
    u = unit((aim[0] - ball[0], aim[1] - ball[1]))
    rx, ry = me[0] - ball[0], me[1] - ball[1]
    along = rx * u[0] + ry * u[1]
    perp = -rx * u[1] + ry * u[0]
    heading = heading_for(u)
    tol = (ALIGN_TOL + ALIGN_TOL_PER_CM * (-along)) * (KEEP_PUSH_TOL if pushing else 1.0)
    if along < -R * (0.3 if pushing else 0.6) and abs(perp) <= tol:
        return [ball[0] + u[0] * PUSH_DIST, ball[1] + u[1] * PUSH_DIST], heading, "push"
    back = BEHIND_DIST + min(FUNNEL * abs(perp), FUNNEL_MAX)
    behind = clamp_in_field([ball[0] - u[0] * back, ball[1] - u[1] * back], OUT_MARGIN)
    if along > -R * 0.6 and dist(me, ball) < BEHIND_CLEAR:
        side = 1.0 if perp >= 0 else -1.0
        step = [me[0] - u[1] * side * 20.0 - u[0] * 10.0, me[1] + u[0] * side * 20.0 - u[1] * 10.0]
        return clamp_in_field(step, OUT_MARGIN), heading, "get behind"
    return around_ball(me, behind, ball), heading, "get behind"


class NoDribblerStriker(StrikerStrategy):

    def update(self, world, compass, mate, line_touches):
        out = super().update(world, compass, mate, line_touches)
        self.speed = {**self.speed, "max_accel": MAX_ACCEL}
        return out

    def attack(self, world, compass, me, ball):
        was_pushing = self.phase.endswith("push")
        target, heading, _ = self._go_for_ball(world, me, ball)
        if self.phase in ("screen", "restart orbit"):
            return target, heading, False

        centres = self.box_centres(world, me)
        b = lead_ball(me, ball, world.ball_vel)
        goal = best_aim(b, centres)[0] if AIM_AT_GAP else (0.0, field.ATTACK_GOAL_Y)
        target, heading, self.phase = get_behind(me, b, choose_push_aim(b, goal), was_pushing)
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
