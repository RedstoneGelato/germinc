"""The striker for a robot without a dribbler on the RCJA field.
It plays like StrikerStrategy (strategy.py), but it never holds the ball: it drives to the spot behind the ball, on the
line from their goal through the ball, and then pushes the ball along that line into the goal.
main_attack.py uses it when AttackRobot.NO_DRIBBLER_STRATEGY is True in robot_config.py.

The words used here (me, robots, room, ...) are explained at the top of strategy.py."""
import math

import field
import robot_config as cfg
from strategy import (FIELD_MARGIN, HELD_BALL, R, THEIR_GOAL, StrikerStrategy, around_ball, best_aim, clamp_in_field,
                      room_on)
from utils import arrow_to, clamp, dist, dot, facing, heading_for, left_of, move

# ======== Settings (cm)

AIM_AT_GAP = False          # True = push the ball at the open part of the goal, False = always at the middle
KICK_RANGE = 75.0           # it kicks only when the open shot is shorter than this
KICK_POST_MARGIN = 5.0      # the kick must go this far inside the posts
BEHIND_DIST = R + 12.0      # it lines up this far behind the ball
ALIGN_TOL = 6.0             # it is lined up when it is at most this far beside the pushing line ...
ALIGN_TOL_PER_CM = 0.2      # ... plus this much for every cm it is behind the ball
PUSH_DIST = 25.0            # when it is lined up it drives to a point this far past the ball
PUSH_SPD = 1.0              # speed while it pushes the ball
LEAD_SPEED = 100.0          # cm/s: our speed when working out where a rolling ball will be when we get there
LEAD_TIME_MAX = 0.6         # s: never look further ahead than this
KEEP_PUSH_TOL = 2.0         # while it pushes it may be this many times as far off the line as when it began
BEHIND_CLEAR = HELD_BALL + 6.0    # it goes round the ball at least this far from it
LINE_UP_SLOW = 40.0         # from this far before the spot behind the ball it slows down ...
LINE_UP_SPD_MIN = 0.4       # ... to this speed right at the spot
FUNNEL = 1.0                # for every cm it is off the line, the spot behind the ball is this many cm further back ...
FUNNEL_MAX = 30.0           # ... but never more than this
MAX_ACCEL = 10.0            # biggest change of a wheel's speed in a second (1 = BASE_SPEED): lower = smoother
SPOT_REACHED = 8.0          # ball near the edge: this close to the nearest spot it can stand on counts as there
FACE_MAX = math.radians(40)     # it turns at most this far away from straight up the field


def can_stand_at(point):
    """True when the robot fits there: the point is FIELD_MARGIN inside the edge of the field."""
    return field.inside_play_area(point[0], point[1], FIELD_MARGIN)


def push_aim(ball, goal):
    """Where to push the ball: the goal, or else the first other aim for which the robot can stand behind the ball."""
    y = field.ATTACK_GOAL_Y
    for aim in (goal, (ball[0] * 0.5, y), (0.0, y), (ball[0], ball[1] + 100.0), (0.0, 0.0)):
        if can_stand_at(move(ball, arrow_to(ball, aim), -BEHIND_DIST)):
            return aim
    return goal


def face_along(way):
    """The heading along the arrow, but at most FACE_MAX from straight up the field."""
    return clamp(heading_for(way), -FACE_MAX, FACE_MAX)


def get_behind(me, ball, aim, was_pushing):
    """Gives (target, heading, step). The step is "push" when we are behind the ball on the line from aim through the
    ball, else "get behind". was_pushing = it pushed in the last tick: then the line is KEEP_PUSH_TOL times wider."""
    push_way = arrow_to(ball, aim)
    sideways = left_of(push_way)
    from_ball = (me[0] - ball[0], me[1] - ball[1])
    along = dot(from_ball, push_way)            # negative = we are behind the ball
    beside = dot(from_ball, sideways)
    heading = face_along(push_way)

    line_width = (ALIGN_TOL + ALIGN_TOL_PER_CM * (-along)) * (KEEP_PUSH_TOL if was_pushing else 1.0)
    if along < -R * (0.3 if was_pushing else 0.6) and abs(beside) <= line_width:
        return move(ball, push_way, PUSH_DIST), heading, "push"

    # the spot behind the ball: further back when we are off the line, but only as far as the robot can stand there
    back = BEHIND_DIST + min(FUNNEL * abs(beside), FUNNEL_MAX)
    while back > BEHIND_DIST and not can_stand_at(move(ball, push_way, -back)):
        back = max(BEHIND_DIST, back - 5.0)
    spot = move(ball, push_way, -back)
    nearest_spot = clamp_in_field(spot)

    if not can_stand_at(spot) and along < -R * 0.3:
        # the ball is too near the edge to get right behind it: push it from the nearest spot the robot can reach
        if dist(me, nearest_spot) < SPOT_REACHED or (was_pushing and dist(me, ball) < back + 10.0):
            to_ball = arrow_to(me, ball)
            return move(ball, to_ball, PUSH_DIST), face_along(to_ball), "push"

    if along > -R * 0.6 and dist(me, ball) < BEHIND_CLEAR:      # right beside or in front of the ball: back round it
        near_side = 1.0 if beside >= 0 else -1.0
        for side in (near_side, -near_side):
            step = move(move(me, sideways, side * 20.0), push_way, -10.0)
            if can_stand_at(step):
                break
        return clamp_in_field(step), heading, "get behind"
    return around_ball(me, nearest_spot, ball), heading, "get behind"


def lead_ball(me, ball, ball_speed):
    """Where a rolling ball will be when we get to it."""
    seconds = min(dist(me, ball) / LEAD_SPEED, LEAD_TIME_MAX)
    return clamp_in_field(move(ball, ball_speed, seconds), -cfg.BALL_RADIUS)


def shot_open(compass, me, robots):
    """True when a kick straight ahead goes into their goal: near enough, between the posts and past every robot."""
    ahead = facing(compass)
    if ahead[1] < 0.2:          # not facing up the field
        return False
    distance = (field.ATTACK_GOAL_Y - me[1]) / ahead[1]
    crosses_line_at = move(me, ahead, distance)
    between_posts = abs(crosses_line_at[0]) <= field.GOAL_W / 2 - cfg.BALL_RADIUS - KICK_POST_MARGIN
    return 0 < distance < KICK_RANGE and between_posts and room_on(me, crosses_line_at, robots) > 0


class NoDribblerStriker(StrikerStrategy):
    """StrikerStrategy with one state for everything it does with the ball: PUSH_BALL."""

    def __init__(self):
        super().__init__()
        self.pushing = False            # it pushed the ball in the last loop

    def update(self, world, mate):
        action = super().update(world, mate)
        action.settings["max_accel"] = MAX_ACCEL
        return action

    def choose_state(self):
        state = super().choose_state()
        if state in ("JUKE", "PRESS", "CHASE"):
            return "PUSH_BALL"
        self.pushing = False
        return state

    def play_state(self):
        return self.push_ball() if self.state == "PUSH_BALL" else super().play_state()

    def push_ball(self):
        """Get behind the ball and push it into their goal."""
        me, robots = self.me, self.robots
        meet = lead_ball(me, self.ball, self.world.ball_vel)        # where the ball is when we get there
        goal = best_aim(meet, robots)[0] if AIM_AT_GAP else THEIR_GOAL
        target, heading, step = get_behind(me, meet, push_aim(meet, goal), self.pushing)
        self.pushing = step == "push"
        if self.pushing:
            speed = PUSH_SPD
            way_round = self.avoid(me, meet, robots, ignore_near=meet)
            if way_round is not meet:       # a robot is between us and the ball
                target = way_round
        else:
            speed = min(1.0, LINE_UP_SPD_MIN + dist(me, target) / LINE_UP_SLOW)
            target = self.avoid(me, target, robots, ignore_near=meet)
        action = self.go_to(target, speed, heading)
        action.dribbler = False
        action.kick = self.has_ball and shot_open(self.compass, me, robots)
        return action
