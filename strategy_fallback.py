"""What the robots do while they don't know where they are on the field (world.pose.confident is False).

RoughFrame      The camera sees a goal: works out a rough position, so that the normal strategy can go on playing.
GoalieFallback  } No goal gives a position: very simple play with what the camera sees. All places here are seen from
StrikerFallback } the robot: [cm to the right, cm ahead], and the robot itself is at (0, 0).

strategy.py and strategy_int.py use these classes."""
import math
import time

import field
import robot_config as cfg
from utils import angle_diff, arrow_to, clamp, heading_for, move, share, unit
from world import GOAL_POSE_STD, Pose, position_from_goal_centres

R = cfg.ROBOT_RADIUS

# ======== Settings (TUNE, cm)

# ---- both robots
GOAL_CENTRE_Y = field.ATTACK_GOAL_Y + field.GOAL_DEPTH / 2      # the camera sees the middle of the goal here
BALL_VEL_SMOOTH = 0.3       # ball speed: the part that a new measurement counts (1 = only the newest)
BALL_VEL_MAX = 400.0        # cm/s: a faster ball is a measuring mistake

# ---- goalie
GOALIE_DIST = 20.0          # it stands this far from the middle of our goal
GOALIE_FRONT = R + 3.0      # ... and at least this far in front of it
GOALIE_CLEAR_DIST = 35.0    # it drives into the ball when the ball is closer than this to the goal and to the robot
GOALIE_DRIBBLER_DIST = 25.0     # dribbler on when the ball is closer than this
GOALIE_KICK_TOL = math.radians(35)      # it kicks when it faces up the field this closely
BLOCK_SPEED = 20.0          # cm/s: a ball that comes at our goal faster than this is a shot ...
BLOCK_TIME = 1.5            # ... when it arrives within this many seconds ...
BLOCK_SIDE = 35.0           # ... at most this far beside the middle of the goal

# ---- striker without the ball
MIDFIELD_FROM_GOAL = 90.0   # ball not seen: it waits this far in front of their goal ...
ADVANCE_Y = 60.0            # ... or drives this far ahead when it does not see that goal
HOME_DIST = 25.0            # no goalie and ball not seen: it stands this far in front of our goal
CHASE_MARGIN = R + 4.0      # it stays this far inside the field lines while it goes for the ball ...
CARRY_MARGIN = R + 16.0     # ... and this far with the ball

# ---- striker with the ball
DEFAULT_GOAL = [0.0, 200.0]         # where it thinks their goal is when it does not see it: straight ahead
KICK_FACING = math.radians(10)      # it kicks when it faces the goal this closely ...
KICK_RANGE = 75.0                   # ... and is closer to it than this
QUICK_SHOT_TIME = 1.0               # in the first seconds with the ball it also kicks ...
QUICK_SHOT_FACING = math.radians(6) # ... when it faces the goal this closely ...
QUICK_SHOT_RANGE = 130.0            # ... and is closer to it than this


# ======== A rough position

class RoughWorld:
    """The world with some of its values replaced. Every value that is not replaced comes from the real world."""

    def __init__(self, world, **values):
        self._world = world
        self.__dict__.update(values)

    def __getattr__(self, name):        # Python calls this for a name that this object does not have itself
        return getattr(self._world, name)


class RoughFrame:
    """Works out a rough position from the goals the camera sees. view() gives a world with that position in it."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ball_before = None         # the last ball: (place, time)
        self.ball_vel = [0.0, 0.0]
        self.frame_id = None            # the last camera picture it used

    def view(self, world, mate=None):
        """The world with a rough position, and with ball and robots placed on the field from there. None if the camera
        sees no goal."""
        me = position_from_goal_centres(world.attack_goal, world.own_goal)
        if me is None:
            self.reset()
            return None
        now = time.monotonic()
        pose = Pose(me[0], me[1], GOAL_POSE_STD, now, getattr(world.pose, "dh", 0.0))

        ball = None
        if world.ball is not None:
            ball = [world.ball[0] + me[0], world.ball[1] + me[1]]
        elif mate and mate.get("bot active") == 1 and mate.get("ball"):     # we don't see it, but the other robot does
            ball = list(mate["ball"])
        if world.frame_id != self.frame_id:
            self.frame_id = world.frame_id
            self.update_ball_speed(None if world.ball_hidden else ball, now)

        obstacles = [([place[0] + me[0], place[1] + me[1]], size) for place, size in world.obstacles]
        opponents = []
        for front, _ in obstacles:      # the camera measures the front of a robot: its middle is R further away
            distance = math.hypot(front[0] - me[0], front[1] - me[1]) or 1.0
            middle = (front[0] + (front[0] - me[0]) / distance * R, front[1] + (front[1] - me[1]) / distance * R)
            if field.inside_play_area(middle[0], middle[1], -R):
                opponents.append(middle)
        return RoughWorld(world, pose=pose, ball_field=ball, ball_vel=list(self.ball_vel), obstacles_field=obstacles,
                          opponents=opponents, opponent_vel=[[0.0, 0.0]] * len(opponents))

    def update_ball_speed(self, ball, now):
        """Works out how fast the ball rolls from where it was in the last picture."""
        before = self.ball_before
        if ball is None:
            if before is None or now - before[1] > 0.3:
                self.ball_vel, self.ball_before = [0.0, 0.0], None
            return
        if before is not None and now - before[1] > 1e-3:
            seconds = now - before[1]
            speed = [(ball[0] - before[0][0]) / seconds, (ball[1] - before[0][1]) / seconds]
            if math.hypot(speed[0], speed[1]) < BALL_VEL_MAX:
                old, new = 1 - BALL_VEL_SMOOTH, BALL_VEL_SMOOTH
                self.ball_vel = [self.ball_vel[0] * old + speed[0] * new, self.ball_vel[1] * old + speed[1] * new]
        self.ball_before = (list(ball), now)


# ======== Simple play. update() gives (target, heading, dribbler, kick, speed), the target seen from the robot. The
# speed is 0 to 1, or None = chosen from the distance

def keep_in_field(target, world, margin):
    """The target, moved so that it stays margin cm inside the field lines. Unchanged when no goal is seen."""
    if world.attack_goal is not None:
        goal = world.attack_goal.centre
        me = (-goal[0], GOAL_CENTRE_Y - goal[1])
    elif world.own_goal is not None:
        goal = world.own_goal.centre
        me = (-goal[0], -GOAL_CENTRE_Y - goal[1])
    else:
        return target
    x_max, y_max = field.PLAY_W / 2 - margin, field.PLAY_L / 2 - margin
    return [clamp(me[0] + target[0], -x_max, x_max) - me[0], clamp(me[1] + target[1], -y_max, y_max) - me[1]]


def chase_seen_ball(ball):
    """Comes at the ball in a curve, so that we get behind it. Gives (target, heading, dribbler, speed)."""
    distance = math.hypot(ball[0], ball[1])
    angle = math.degrees(math.atan2(ball[0], ball[1]))      # 0 = straight up the field, + = to the right
    if abs(angle) > 150.0 and distance < 70.0:              # the ball is behind us: go past it on one side first
        side = math.copysign(1.0, -ball[0] or 1.0)
        return [ball[0] + side * (R + cfg.BALL_RADIUS + 10.0), ball[1]], 0.0, False, 1.0

    def soften(x, wide=76.0):
        """Makes small angles much smaller and leaves big ones about the same."""
        return x * (1 - 1 / (1 + abs(x / wide) ** 3))

    # the closer we are, the more we steer past the ball
    way = angle + (clamp(angle * 1.7, -180.0, 180.0) - angle) * share(distance, 90.0, 20.0)
    way = way + (180.0 * soften(way) / soften(180.0) - way) * share(distance, 50.0, 20.0)
    target = [math.sin(math.radians(way)) * 40, math.cos(math.radians(way)) * 40]

    heading = 0.0
    if distance <= 55.0 and abs(angle) <= 60.0:             # close and ahead: turn to the ball
        far_away = share(distance, 22, 50)
        straight_ahead = max(0.0, 1 - 1.5 * abs(angle) / 90)
        heading = math.radians(-angle) * (1 - far_away * straight_ahead)
    speed = 0.8 + 0.2 * share(distance, 30, 45)
    if distance < 25:
        speed *= 0.6
    return target, heading, distance <= 33 and abs(angle) <= 45, speed


class GoalieFallback:

    def update(self, world):
        ball = world.ball
        if world.own_goal is None:              # it does not see our goal: stand still
            return [0.0, 0.0], 0.0, False, False, None
        goal = world.own_goal.centre
        if ball is None:                        # it does not see the ball: stand in the middle of the goal
            return [goal[0], goal[1] + GOALIE_DIST + 6.0], 0.0, False, False, None
        if world.ball_in_capture:               # it has the ball: turn up the field and kick
            return [0.0, 0.0], 0.0, True, abs(angle_diff(world.compass, 0.0)) < GOALIE_KICK_TOL, None

        from_goal = arrow_to(goal, ball)
        ball_distance = math.hypot(*ball)
        if math.dist(ball, goal) < GOALIE_CLEAR_DIST and ball_distance < GOALIE_CLEAR_DIST:     # push the ball away
            return move(ball, from_goal, 10.0), 0.0, ball_distance < GOALIE_DRIBBLER_DIST, False, 0.7

        target = self.block(ball, getattr(world, "ball_vel", (0.0, 0.0)), goal)
        slow_from = 25.0
        if target is None:                      # no shot: stand between the ball and the goal
            target = move(goal, from_goal, GOALIE_DIST)
            target[1] = max(target[1], goal[1] + GOALIE_FRONT)
            slow_from = 15.0
        return target, 0.0, False, False, clamp(math.hypot(*target) / slow_from, 0.1, 1.0)

    @staticmethod
    def block(ball, ball_speed, goal):
        """Where a shot at our goal will cross the line that the goalie stands on. None if there is no shot."""
        if ball_speed[1] >= -BLOCK_SPEED or ball[1] <= goal[1]:
            return None
        line_y = goal[1] + GOALIE_FRONT
        seconds = (line_y - ball[1]) / ball_speed[1]
        x = ball[0] + ball_speed[0] * seconds
        return [x, line_y] if abs(x - goal[0]) < BLOCK_SIDE and seconds < BLOCK_TIME else None


class StrikerFallback:

    def __init__(self):
        self.won_at = None              # when it got the ball

    def reset(self):
        self.won_at = None

    def update(self, world, goalie_on):
        if world.ball_in_capture:
            return self.carry_ball(world)
        self.won_at = None
        if world.ball is None:
            return self.waiting_place(world, goalie_on), 0.0, False, False, None
        target, heading, dribbler, speed = chase_seen_ball(world.ball)
        return keep_in_field(target, world, CHASE_MARGIN), heading, dribbler, False, speed

    @staticmethod
    def waiting_place(world, goalie_on):
        """The ball is not seen: go up the field when our goalie plays, else stand in front of our goal."""
        if goalie_on:
            if world.attack_goal is None:
                return [0.0, ADVANCE_Y]
            goal = world.attack_goal.centre
            return [goal[0], goal[1] - MIDFIELD_FROM_GOAL]
        if world.own_goal is None:
            return [0.0, -50.0]
        goal = world.own_goal.centre
        return [goal[0], goal[1] + HOME_DIST + R]

    def carry_ball(self, world):
        """Drive at their goal with the ball and kick when it faces the goal."""
        now = time.monotonic()
        if self.won_at is None:
            self.won_at = now
        goal = world.attack_goal.centre if world.attack_goal is not None else DEFAULT_GOAL
        heading = heading_for(goal)
        kick = False
        if world.attack_goal is not None:
            turned_away = abs(angle_diff(heading, world.compass))
            distance = math.hypot(goal[0], goal[1])
            just_got_it = now - self.won_at < QUICK_SHOT_TIME
            quick_shot = just_got_it and turned_away < QUICK_SHOT_FACING and distance < QUICK_SHOT_RANGE
            kick = quick_shot or (turned_away < KICK_FACING and distance < KICK_RANGE)
        way = unit(goal)
        return keep_in_field([way[0] * 40, way[1] * 40], world, CARRY_MARGIN), heading, True, kick, 1.0
