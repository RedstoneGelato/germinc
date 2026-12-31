"""What the robots decide to do on the international field (python main_attack.py --int, main_defence.py --int).
It is built like strategy.py, for the bigger field with walls and with the international rules: the robots must stay off
the pushing lines in the penalty areas and off the walls, and the ball stays in play up to the walls.

  GoalieStrategy    the defending robot: stays in front of our goal, blocks shots, clears the ball
  StrikerStrategy   the attacking robot: gets the ball, swings past their goalie (juke) and shoots

common.py calls update(world, mate) 100 times a second.
  in:   world = what the robot knows: where it is, the ball, the other robots (World in world.py)
        mate  = the last message of our other robot
  out:  an Action = which way to drive, how far, how fast, which way to face, dribbler, kick, message

update() has three parts, and both robots are built the same way:

    self.look(world, mate)              # PART 1: what is going on?
    self.state = self.choose_state()    # PART 2: which state are we in? The first line of a list of ifs that fits
    action = self.play_state()          # PART 3: each state has one method that decides direction and speed

After that BoxGuard changes the direction when it would take the robot too far into a penalty area or into a wall.

To change WHEN the robot does something, change choose_state(). To change HOW it does it, change the method of that
state. To add a state: write a method, add it to the list in play_state(), and add a line to choose_state().

Contents:
  1. Words and sizes
  2. Action
  3. The goalie: settings, then GoalieStrategy
  4. The striker: settings, then StrikerStrategy
  5. BoxGuard: off the pushing lines and the walls
  6. Tools: small functions that both robots use

Words used here:
  me          our own position: the centre of the robot, (x, y) in cm on the field. y goes up towards their goal
  ball        the ball's position on the field
  robots      the centres of all other robots we see: [(x, y), ...]. opponents = only the robots of the other team
  heading     a direction in radians: 0 = up the field towards their goal, + = to the left
  compass     the heading that the robot has right now
  room        cm of free space between a line (a shot, a path) and the nearest robot. Below 0 = it hits the robot
  arrow       a direction as (x, y), 1 cm long. move(point, arrow, cm) goes that many cm along it (see utils.py)
  depth       how many cm a point is inside a penalty area (field.penalty_depth). Negative = outside. The pushing line
              is field.PUSHING_LINE cm inside the edge. area: -1 = our penalty area, 1 = theirs"""
import math
import time

import field_int as field
field.install()     # from here on "import field" gives field_int.py, in every file
import robot_config as cfg  # noqa: E402  (after install(): it sets cfg.MAX_OUT for these walls)
from strategy_fallback import GoalieFallback, RoughFrame, StrikerFallback  # noqa: E402
from utils import (angle_diff, arrow_to, clamp, dist, dist_to_segment, dot, facing, heading_for,  # noqa: E402
                   heading_to, left_of, move, share, unit)

# ======== 1. Words and sizes (cm, seconds and radians)

R = cfg.ROBOT_RADIUS                    # two robots touch when their centres are 2 * R apart
HELD_BALL = R + cfg.BALL_RADIUS         # from the robot's centre to the centre of a ball in the dribbler
THEIR_GOAL = (0.0, field.ATTACK_GOAL_Y)     # the middle of the goal we attack
OUR_GOAL = (0.0, field.OWN_GOAL_Y)          # the middle of the goal we defend
FIELD_MARGIN = R + 4.0          # the striker's targets stay this far inside the edge of the field
OUT_MARGIN = -cfg.MAX_OUT       # the furthest out a target may be, just off the walls (negative margin = outside)
BOX_POKE = 6.0                  # a robot in a penalty area still sticks out of it by at least this much
GOALIE_LINE_D = field.PENALTY_D - R + BOX_POKE      # the goalie's usual distance from our goal line


# ======== 2. Action: the answer of a strategy

class Action:
    """What the robot should do now. common.py makes the wheels, the dribbler and the kicker do it."""

    def __init__(self, direction=0.0, distance=0.0, speed=None, facing=0.0, dribbler=False, kick=False, **settings):
        self.direction = direction      # which way to drive: 0 = up the field, + = to the left (radians)
        self.distance = distance        # how far it is (cm). The robot brakes for the last cm. 0 = stand still
        self.speed = speed              # 0 to 1 (1 = BASE_SPEED in robot_config). None = chosen from the distance
        self.facing = facing            # the heading to turn to
        self.dribbler = dribbler        # True = spin the dribbler
        self.kick = kick                # True = fire the solenoid
        self.message = {}               # what our other robot is told
        self.settings = settings        # more for the drive, for example turn_max=0.5 (see Mover.step in motion.py)


def drive_to(me, point, speed=None, heading=0.0, dribbler=False, kick=False, **settings):
    """The Action for driving from me to a point on the field while turning to the heading."""
    return Action(heading_to(me, point), dist(me, point), speed, heading, dribbler, kick, **settings)


# ======== 3. The goalie

# ---- guarding: standing between the ball and our goal (guard_spot)
GUARD_COVER = 0.6           # it goes out this part of the ball's distance from our goal line ...
GUARD_MAX_OUT = 36.0        # ... but at most this far
GUARD_GAP = 5.0             # ... and it stays this far from the ball
GUARD_LEAD = 0.1            # s: it goes to where the ball will be this much later ...
GUARD_LEAD_OPP = 0.08       # ... and this much when an opponent has the ball, with that opponent's speed
GUARD_GAIN = 8.0            # it slows down from this far before its place
GUARD_SMOOTH = 0.3          # how fast it changes speed (0 to 1, higher = faster)
GUARD_STRETCH = 3.0         # it drives as if its place were this many times as far away, so that it goes all the way
GOALIE_FACE_MAX = math.radians(70)      # it turns at most this far to face the ball
MARK_GUARD_ROOM = 2 * R     # the striker marks an opponent that hides the ball: it stays this far from that opponent

# ---- holding the line: the ball is near our goal, stand in its way
HOLD_DIST = 100.0           # the ball is closer to our goal than this
HOLD_OUT = 30.0             # it stands at most this far in front of our goal line
HOLD_SMOOTH = 0.6           # how fast it changes speed
TAKE_SPEED = 25.0           # a free ball slower than this (cm/s) is taken instead

# ---- blocking a shot
BLOCK_SPEED = 20.0          # the ball rolls at our goal faster than this (cm/s) ...
BLOCK_TIME = 1.5            # ... gets there within this many seconds ...
BLOCK_WIDEN = 8.0           # ... and at most this far beside the posts
BLOCK_GAIN = 8.0            # it slows down from this far before the place where it stops the ball
BLOCK_STAY = 5.0            # closer than this sideways it does not move sideways any more

# ---- the ball is beside our goal, almost on the base line: stand against that post
SEAL_X = field.GOAL_W / 2 - 6.0         # the ball is at least this far to the side ...
SEAL_KEEP_X = field.GOAL_W / 2 - 10.0   # ... (this far when the goalie already stands there) ...
SEAL_Y = 25.0               # ... at most this far in front of our goal line ...
SEAL_OPP = 45.0             # ... and a robot is closer to it than this
SEAL_POST_X = field.GOAL_W / 2 - 2.0    # the goalie stands this far from the middle of the goal

# ---- going to the ball
CHALLENGE_DIST = 50.0       # an opponent with the ball closer to our goal than this is tackled
CHALLENGE_UP = 80.0         # a tackle knocks the ball to the side line, this far up the field
DANGER_DIST = 35.0          # a ball in our penalty area closer to the goalie than this is taken
GOALIE_MAX_OUT = 12.0       # it goes to the ball only up to this far in front of our penalty area ...
TAKE_ZONE = 70.0            # ... or further for a free ball that is at most this far in front of our goal line ...
TAKE_MARGIN = 15.0          # ... when the goalie is this much closer to it than everyone else
CLEAR_AWAY_Y = field.OWN_GOAL_Y + 50.0      # a ball lower than this is pushed away from our goal, not at their goal ...
CLEAR_OUT_X = 15.0          # ... towards the side line when it is further to the side than this
STRAIGHT_UP = 0.05          # a free ball at least this much up the field from it (y of the arrow to it) ...
STRAIGHT_DIST = 60.0        # ... and closer than this: it drives straight onto it
STRAIGHT_SPEED = 0.5        # slowest speed for that
DRIBBLER_RANGE = 25.0       # dribbler on when the ball is closer than this

# ---- an opponent pushes against the goalie
PUSHBACK_GAP = 6.0          # gap between the robots that counts as touching
PUSHBACK_ANGLE = math.radians(50)   # it is on the ball's side of us: at most this far from the direction to the ball
PUSHBACK_OUT = 36.0         # it pushes back only up to this far in front of our goal line
KICK_OUT_UP = 1.0           # with the ball: it kicks to a side, this many cm up the field for every cm sideways
KICK_OUT_TOL = 0.4          # it kicks when it is turned this close to that direction (radians)
KICK_OUT_PRESS = 2.0        # while it turns it presses this far into the ball
KICK_OUT_CLEAR = 60.0       # a side is free when this much of the way is

# ---- clearing: the goalie has the ball
PRESSED_GAP = 45.0          # an opponent with a smaller gap to it than this makes it hurry
CLEAR_PATH = 60.0           # this much of the way ahead must be free for a kick in a hurry ...
CLEAR_PATH_CALM = 50.0      # ... and this much for a normal kick
CLEAR_TURN = math.radians(60)   # a normal kick points at most this far away from straight up the field

# ---- the ball is in their third: wait at the neutral spot where a pushing call would put the ball
PUSH_CALL_Y = field.PLAY_L / 6      # the ball is higher than this
PUSH_CALL_GAP = 5.0         # no opponent is close to having the ball, by this many cm (their goalie does not count) ...
PUSH_CALL_HOLD = 0.5        # ... now or in the last seconds
PUSH_CALL_IN = 22.0         # it waits this far from the spot towards the middle ...
PUSH_CALL_BELOW = 19.0      # ... and this far below it
PUSH_CALL_TIME = 3.0        # for this many seconds after it waited there it takes a ball that is put on the spot ...
PUSH_CALL_ON = 5.0          # ... which means: this close to it


class GoalieStrategy:
    """The defending robot."""

    def __init__(self, has_dribbler=True):
        self.has_dribbler = has_dribbler
        self.state = "GUARD"
        self.possession = None              # who has the ball: "us", "them" or None
        self.out_side = None                # the side it is going to kick the ball out to: 1 = right, -1 = left
        self.call_spot = None               # the neutral spot where it waited last (wait_for_push_call) ...
        self.call_spot_at = -1e9            # ... and when (-1e9 = long ago)
        self.not_theirs_at = -1e9           # when no opponent was close to having the ball
        self.striker = None                 # a StrikerStrategy, while our striker is off
        self.avoid = Avoider()
        self.box_guard = BoxGuard()
        self.kick_timer = KickTimer()
        self.mate_memory = MateMemory()
        self.rough = RoughFrame()           # works out a rough position from the goals it sees
        self.fallback = GoalieFallback()    # plays when it does not know where it is at all

    def reset(self):
        """The robot was paused."""
        self.rough.reset()

    def update(self, world, mate):
        """Called every loop. mate = the striker's last message (a dictionary, or None)."""
        self.look(world, mate)
        self.state = self.choose_state()
        action = self.play_state()
        action.kick = action.kick and self.kick_timer.ready(self.world)
        action.message = {"state": self.state}
        self.box_guard.check(action, self.world.pose, {-1: R - BOX_POKE, 1: R - BOX_POKE})
        return action

    # ---- PART 1: what is going on?

    def look(self, world, mate):
        self.now = time.monotonic()
        self.mate = mate = self.mate_memory(mate)
        sure = world.pose is not None and world.pose.confident
        self.world = world = world if sure else self.rough.view(world, mate) or world
        self.lost = world.pose is None or not world.pose.confident      # we don't know where we are
        self.striker_on = mate_active(mate)
        if self.striker_on:
            self.striker = None
        self.possession = possession(world, mate)
        if self.lost or not self.striker_on:
            return

        self.me = (world.pose.x, world.pose.y)
        self.compass = world.compass
        self.ball = world.ball_field                    # None = not seen
        self.has_ball = world.ball_in_capture           # it is in our dribbler
        self.opponents = world.opponents
        self.robots = robot_centres(self.me, world.obstacles_field)
        sees_ball = world.ball_own_field is not None and world.ball_hidden is None
        self.marked = None if sees_ball else mate.get("marking")    # where the opponent is that the striker marks

        self.pusher = None if self.ball is None else shover(self.me, self.ball, self.robots)
        if self.pusher is None:
            self.out_side = None
        if self.ball is not None and not any(self.almost_has_ball(opponent) for opponent in self.opponents):
            self.not_theirs_at = self.now

    def almost_has_ball(self, opponent):
        """True when the opponent has the ball or is close to it. Never for a robot partly in its own penalty area."""
        return dist(opponent, self.ball) <= R + OPP_ON_BALL + PUSH_CALL_GAP and not in_their_area(opponent)

    # ---- PART 2: which state? The list is read from the top, and the first line that fits counts

    def choose_state(self):
        if self.lost:
            return "LOST"
        if not self.striker_on:
            return "PLAY_STRIKER"
        if self.ball is None:
            return "GUARD_MARKED" if self.marked else "NO_BALL"
        if self.should_seal_post():
            return "SEAL_POST"
        if self.should_hold_line():
            return "HOLD_LINE"
        if self.pusher is not None and self.has_ball and self.has_dribbler:
            return "KICK_OUT"
        if self.pusher is not None and self.me[1] < field.OWN_GOAL_Y + PUSHBACK_OUT:
            return "PUSH_BACK"
        if self.can_clear():
            return "CLEAR"
        if self.shot_spot() is not None and not self.ball_put_on_spot() and not contested(self.ball, self.robots):
            return "BLOCK_SHOT"
        if self.should_take_ball():
            return "TAKE_BALL"
        if self.marked:
            return "GUARD_MARKED"
        if self.push_call_likely():
            return "WAIT_FOR_CALL"
        return "GUARD"

    def can_clear(self):
        """True when we have the ball, and no opponent has it too."""
        return self.has_ball and self.has_dribbler and carrier(self.ball, self.opponents) is None

    def should_seal_post(self):
        """True when the ball is beside our goal, almost on the base line, with another robot near it."""
        from_middle = SEAL_KEEP_X if self.state == "SEAL_POST" else SEAL_X
        beside_goal = abs(self.ball[0]) > from_middle and self.ball[1] < field.OWN_GOAL_Y + SEAL_Y
        return beside_goal and not self.has_ball and any(dist(robot, self.ball) < SEAL_OPP for robot in self.robots)

    def should_hold_line(self):
        """True when the ball is near our goal and we don't touch it. Not for a slow free ball that the goalie can take,
        or a shot that it can block."""
        if self.marked or self.possession == "us" or dist(self.ball, OUR_GOAL) > HOLD_DIST:
            return False
        if dist(self.me, self.ball) < HELD_BALL - 1.0:
            return False
        if self.possession == "them":
            return not self.ball_put_on_spot()
        slow = math.hypot(*self.world.ball_vel) < TAKE_SPEED
        can_take_it = self.first_at_ball() or self.ball_put_on_spot() or (slow and self.should_take_ball())
        return not can_take_it and self.shot_spot() is None

    def should_take_ball(self):
        """True when the goalie should go to the ball: to tackle an opponent near our goal, or to get a free ball."""
        me, ball = self.me, self.ball
        if self.ball_put_on_spot() or self.first_at_ball():
            return True
        if me[1] > field.OWN_GOAL_Y + field.PENALTY_D + GOALIE_MAX_OUT:
            return False
        if self.possession == "them":
            return dist(ball, OUR_GOAL) < CHALLENGE_DIST
        in_our_box = abs(ball[0]) < field.PENALTY_W / 2 and ball[1] < field.OWN_GOAL_Y + field.PENALTY_D
        return in_our_box and dist(me, ball) < DANGER_DIST

    def first_at_ball(self):
        """True when nobody has the ball, it is near our goal and the goalie is the first at it. The striker only counts
        for a ball at the side: it does not go near our penalty area."""
        ball = self.ball
        if self.possession == "them" or ball[1] > field.OWN_GOAL_Y + TAKE_ZONE or not reachable(ball):
            return False
        others = list(self.opponents)
        if self.mate.get("pos") and abs(ball[0]) > BOX_SIDE_X:
            others.append(self.mate["pos"])
        return all(dist(self.me, ball) + TAKE_MARGIN < dist(other, ball) for other in others)

    def ball_put_on_spot(self):
        """True when the referee has just put the ball on the neutral spot where the goalie waited."""
        return (self.call_spot is not None and self.now - self.call_spot_at < PUSH_CALL_TIME and not self.has_ball
                and dist(self.ball, self.call_spot) < PUSH_CALL_ON)

    def push_call_likely(self):
        """True when the ball is in their third and they don't have it: a pushing call would put it in our half."""
        return (self.ball[1] > PUSH_CALL_Y and self.now - self.not_theirs_at < PUSH_CALL_HOLD
                and self.push_call_spot() is not None)

    def push_call_spot(self):
        """The neutral spot where a pushing call puts the ball: the free one that is furthest from the ball. None when
        that one is not in our half."""
        others = self.opponents + ([self.mate["pos"]] if self.mate.get("pos") else [])
        free = [spot for spot in field.NEUTRAL_SPOTS if all(dist(spot, other) > R + 10.0 for other in others)]
        spot = max(free or field.NEUTRAL_SPOTS, key=lambda s: dist(s, self.ball))
        return spot if spot[1] < 0 else None

    def shot_spot(self):
        """The ball rolls at our goal: the nearest place where the goalie can stop it. None when it doesn't."""
        me, ball, ball_speed = self.me, self.ball, self.world.ball_vel
        lowest_y = field.OWN_GOAL_Y + GOALIE_LINE_D
        if ball_speed[1] > -BLOCK_SPEED or ball[1] < lowest_y:
            return None
        seconds_to_goal = (field.OWN_GOAL_Y - ball[1]) / ball_speed[1]
        x_at_goal = ball[0] + ball_speed[0] * seconds_to_goal
        if seconds_to_goal > BLOCK_TIME or abs(x_at_goal) > field.GOAL_W / 2 + BLOCK_WIDEN:
            return None

        from_ball = (me[0] - ball[0], me[1] - ball[1])
        seconds_to_nearest = dot(from_ball, ball_speed) / (ball_speed[0] ** 2 + ball_speed[1] ** 2)
        seconds_to_lowest = (lowest_y - ball[1]) / ball_speed[1]
        spot = move(ball, ball_speed, max(0.0, min(seconds_to_nearest, seconds_to_lowest)))
        x_max = field.GOAL_W / 2 + R
        return [clamp(spot[0], -x_max, x_max), spot[1]]

    # ---- PART 3: what to do in each state

    def play_state(self):
        plays = {
            "LOST": self.lost_play,
            "PLAY_STRIKER": self.play_striker,
            "NO_BALL": self.guard_middle,
            "GUARD_MARKED": self.guard_marked,
            "SEAL_POST": self.seal_post,
            "HOLD_LINE": self.hold_line,
            "KICK_OUT": self.kick_out,
            "PUSH_BACK": self.push_back,
            "CLEAR": self.clear_ball,
            "BLOCK_SHOT": self.block_shot,
            "TAKE_BALL": self.take_ball,
            "WAIT_FOR_CALL": self.wait_for_push_call,
            "GUARD": self.guard,
        }
        play = plays[self.state]
        return play()

    def face(self, point):
        """The heading towards the point, but never further than GOALIE_FACE_MAX from straight up the field."""
        return clamp(heading_to(self.me, point), -GOALIE_FACE_MAX, GOALIE_FACE_MAX)

    def lost_play(self):
        """We don't know where we are: strategy_fallback.py plays with what the camera sees."""
        target, heading, dribbler, kick, speed = self.fallback.update(self.world)
        return drive_to((0.0, 0.0), target, speed, heading, dribbler, kick, smooth=GUARD_SMOOTH)

    def play_striker(self):
        """Our striker is off: play like a striker."""
        if self.striker is None:
            self.striker = StrikerStrategy()
        action = self.striker.update(self.world, self.mate)
        self.state = "PLAY_STRIKER: " + self.striker.state
        return action

    def guard_middle(self):
        """No ball seen: stand in front of the middle of our goal."""
        return self.stand_at((0.0, field.OWN_GOAL_Y + GOALIE_LINE_D), 0.0)

    def guard(self):
        """Stand between the ball and our goal, a bit ahead of the way it moves."""
        speed, lead = self.world.ball_vel, GUARD_LEAD
        if self.possession == "them" and self.opponents:            # the ball moves along with the opponent that has it
            nearest = self.opponents.index(nearest_to(self.ball, self.opponents))
            speed, lead = self.world.opponent_vel[nearest], GUARD_LEAD_OPP
        soon = move(self.ball, speed, lead)
        return self.stand_at(guard_spot(soon, GUARD_MAX_OUT, GUARD_GAP), self.face(soon))

    def guard_marked(self):
        """The striker marks an opponent that hides the ball: stand between that opponent and our goal."""
        return self.stand_at(guard_spot(self.marked, GUARD_MAX_OUT, MARK_GUARD_ROOM), self.face(self.marked))

    def hold_line(self):
        """Stand on the line from the ball to our goal, not far out, and move along with the ball."""
        return self.stand_at(guard_spot(self.ball, HOLD_OUT, GUARD_GAP), self.face(self.ball), HOLD_SMOOTH)

    def seal_post(self):
        """The ball is beside our goal: stand against that post, so that nobody can push the ball in there."""
        x = min(SEAL_POST_X, abs(self.ball[0]) - 2.0)
        spot = around_ball(self.me, (sign_of(self.ball[0]) * x, field.OWN_GOAL_Y + R), self.ball)
        return drive_to(self.me, spot, 1.0, self.face(self.ball), smooth=GUARD_SMOOTH)

    def stand_at(self, spot, heading, smooth=None):
        """Drive to a guarding place, round the ball when that is in the way."""
        speed = arrive_speed(self.me, spot, GUARD_GAIN)
        if self.ball is not None:
            spot = around_ball(self.me, spot, self.ball)
        action = drive_to(self.me, spot, speed, heading, smooth=smooth or GUARD_SMOOTH)
        action.distance *= GUARD_STRETCH
        return action

    def block_shot(self):
        """The ball rolls at our goal: go to the nearest place where we can stop it."""
        spot = self.shot_spot()
        if abs(spot[0] - self.me[0]) < BLOCK_STAY:
            spot = [self.me[0], spot[1]]
        speed = arrive_speed(self.me, spot, BLOCK_GAIN)
        return drive_to(self.me, spot, speed, self.face(self.ball), smooth=GUARD_SMOOTH)

    def wait_for_push_call(self):
        """Wait at the neutral spot where a pushing call would put the ball, so that we can kick it straight back up."""
        spot = self.push_call_spot()
        self.call_spot, self.call_spot_at = spot, self.now
        place = (spot[0] - sign_of(spot[0]) * PUSH_CALL_IN, spot[1] - PUSH_CALL_BELOW)
        speed = arrive_speed(self.me, place, GUARD_GAIN)
        return drive_to(self.me, place, speed, heading_to(place, spot), smooth=GUARD_SMOOTH)

    def right_behind_ball(self):
        """The place against the ball, on the side of our goal."""
        return move(self.ball, arrow_to(OUR_GOAL, self.ball), -(HELD_BALL - KICK_OUT_PRESS))

    def push_back(self):
        """An opponent pushes against us at the ball: stay right behind the ball and push."""
        return drive_to(self.me, self.right_behind_ball(), 1.0, self.face(self.ball), dribbler=True)

    def kick_out(self):
        """An opponent pushes against us and we have the ball: stay right behind it, turn to a free side and kick."""
        self.out_side = self.choose_out_side()
        heading = heading_for((self.out_side, KICK_OUT_UP))
        turned = abs(angle_diff(heading, self.compass)) < KICK_OUT_TOL
        return drive_to(self.me, self.right_behind_ball(), 1.0, heading, dribbler=True, kick=turned)

    def choose_out_side(self):
        """1 = right, -1 = left: the side it chose before as long as that is free. Else away from the robot that pushes,
        or the other side if only that one is free."""
        def is_free(side):
            end = move(self.me, unit((side, KICK_OUT_UP)), KICK_OUT_CLEAR)
            others = [robot for robot in self.robots if robot is not self.pusher]
            return room_on(self.me, end, others) > 0

        if self.out_side is not None and is_free(self.out_side):
            return self.out_side
        if abs(self.pusher[0] - self.me[0]) > 2.0:
            side = -sign_of(self.pusher[0] - self.me[0])
        else:
            side = sign_of(self.ball[0] or self.me[0])
        return -side if is_free(-side) and not is_free(side) else side

    def clear_ball(self):
        """We have the ball: turn to a free way up the field and kick."""
        me = self.me
        in_a_hurry = any(dist(opponent, me) < 2 * R + PRESSED_GAP for opponent in self.opponents)
        if in_a_hurry:                          # to the side that is away from the nearest opponent
            nearest = nearest_to(me, self.opponents)
            side = -sign_of(nearest[0] - me[0]) if abs(nearest[0] - me[0]) > 2.0 else sign_of(me[0])
            heading, other_side = heading_for((side * 0.6, 1.0)), heading_for((-side * 0.6, 1.0))
            if not self.way_is_free(heading) and self.way_is_free(other_side):
                heading = other_side
            kick = facing(self.compass)[1] > 0.3 and self.way_is_free(self.compass)
        else:                                   # at their goal, or as near to that as CLEAR_TURN lets it
            aim, _ = best_aim(self.ball, self.robots)
            heading = clamp(heading_to(me, aim), -CLEAR_TURN, CLEAR_TURN)
            kick = abs(self.compass) < CLEAR_TURN + 0.1 and self.way_is_free(self.compass, CLEAR_PATH_CALM)
        return drive_to(me, me, None, heading, dribbler=True, kick=kick)

    def way_is_free(self, heading, cm=CLEAR_PATH):
        """True when a kick along the heading passes all robots for this many cm."""
        return room_on(self.me, move(self.me, facing(heading), cm), self.robots) > 0

    def take_ball(self):
        """Go to the ball and push it away from our goal."""
        me, ball = self.me, self.ball
        dribbler = dist(me, ball) < DRIBBLER_RANGE
        to_ball = arrow_to(me, ball)
        if self.possession != "them" and to_ball[1] > STRAIGHT_UP and dist(me, ball) < STRAIGHT_DIST:
            speed = max(STRAIGHT_SPEED, catch_speed(me, ball))
            return drive_to(me, move(ball, to_ball, 8.0), speed, heading_for(to_ball), dribbler, turn_max=cfg.TURN_MAX)

        # we can't drive straight at it: get behind it first, and then push it towards aim
        if self.possession == "them":
            aim = knock_out_aim(ball, me)
        elif ball[1] < CLEAR_AWAY_Y:
            aim = clear_aim(ball)
        else:
            aim, _ = best_aim(ball, self.robots)
        target, heading, step = approach(me, ball, aim)
        if step == "push":
            return drive_to(me, self.avoid(me, target, self.robots, ignore_near=ball), catch_speed(me, ball), heading,
                            dribbler)
        if step == "orbit" and ball[1] > field.OWN_GOAL_Y + R + 3:
            return self.guard()             # going round the ball takes too long: guard the goal instead
        target = self.avoid(me, around_ball(me, target, ball), self.robots, ignore_near=ball)
        return drive_to(me, target, None, heading, dribbler, spd_min=0.5)


# ======== 4. The striker

# ---- waiting for the ball
WAIT_BELOW = R + 11.0       # it waits this far below the neutral spot where the ball comes back
WAIT_FAST_DIST = 30.0       # further from its waiting place than this it drives at full speed
DEFEND_DIST = 35.0          # our goalie is off and no ball seen: it stands this far in front of our goal

# ---- our own penalty area: our goalie is in there
BOX_KEEP = 3 * R            # the striker's centre stays this far off it ...
BOX_SIDE_X = field.PENALTY_W / 2 + 2 * R    # ... but beside it, it may go down this far from the middle

# ---- marking: an opponent near our goal hides the ball
MARK_GAP = -3.0             # gap between the two robots. Negative = it leans on that opponent by this much
MARK_KEEP = 0.3             # s it goes on marking when it sees the ball again, still at that opponent
MARK_LEAD_SPEED = 100.0     # cm/s: our speed when working out where that opponent will be when we get there ...
MARK_LEAD_MAX = 0.6         # ... but never further ahead than this many seconds
MARK_ROUND = math.radians(45)   # going round the opponent to the side of our goal: this far round at a time ...
MARK_ROUND_GAP = 7.0        # ... with this gap
MARK_IR_NOISE = math.radians(20)    # how wrong the direction of the IR sensors may be

# ---- chasing the ball in a curve (angles in degrees)
CHASE_EXAGGERATE = 1.7      # close to the ball it steers this many times the angle to the ball: round behind it
CHASE_FACE_DIST = 55.0      # closer than this it turns to face the ball ...
CHASE_FACE_ANGLE = 60.0     # ... if the ball is at most this far to the side
CHASE_DRIBBLER_DIST = 33.0  # the dribbler is on when the ball is closer than this ...
CHASE_DRIBBLER_ANGLE = 45.0 # ... and at most this far to the side
CHASE_SLOW_DIST = 25.0      # closer than this it slows down to catch the ball ...
CHASE_SLOW_SPEED = 0.6      # ... to this speed
CHASE_CIRCLE_FROM = 25.0    # ball less than this to the side: steer at it. More to the side: more and more ...
CHASE_CIRCLE_FULL = 90.0    # ... along the circle round it, from here on only along the circle
CHASE_BEHIND_ANGLE = 150.0  # the ball is right behind us (more than this many degrees from straight up the field) ...
CHASE_BEHIND_DIST = 70.0    # ... and closer than this: go past it first, on one side ...
CHASE_BEHIND_GAP = HELD_BALL + 10.0     # ... this far beside it
PRESS_SPEED = 0.6           # the ball is right in front of us, too close for the camera: drive on at this speed

# ---- picking up a ball at the edge of the field: straight onto it, facing it
EDGE_RANGE = 45.0           # the ball is closer than this
EDGE_SPEED = 0.6            # speed for the last bit
EDGE_PRESS = 5.0            # it presses this far into the ball
EDGE_WALL_GAP = 2.0         # it stays this much further from the walls than usual

# ---- got the ball near a side line: up along that line first, facing the wall
SIDE_EDGE = 30.0            # "near" = the ball is this close to the line
SIDE_X = field.PLAY_W / 2 - FIELD_MARGIN        # it drives this far from the middle ...
SIDE_SPEED = 0.6            # ... at this speed ...
SIDE_UNTIL_Y = 40.0         # ... up to here

# ---- keeping off robots in their penalty area
NO_CONTACT_GAP = 6.0        # it does not drive towards an opponent in there that is closer than this

# ---- shoving: an opponent is right in front of us with the ball in between
SHOVE_AFTER = 0.3           # s of contact before it pushes
SHOVE_LET_GO = 0.15         # s without contact after which the next contact is a new one
SHOVE_POWER = 1.5           # speed (1 = BASE_SPEED in robot_config)
SHOVE_BALL_X = 5.0          # the ball counts as in between when it is at most this far beside our middle ...
SHOVE_BALL_Y = R + 6.0      # ... and at most this far in front of our centre ...
SHOVE_IR = math.radians(20) # ... or when the IR sensors see it this close to straight ahead
SHOVE_REACH = 2 * R + 2 * cfg.BALL_RADIUS + 3.0     # distance of the robot centres with the ball squeezed in between
SHOVE_KEEP = 4.0            # they may get this much further apart before the shove is over
SHOVE_COS = math.cos(math.radians(35))      # the opponent is at most 35 degrees to the side of where we face
SHOVE_MIN_UP = 0.2          # it is up the field from us (y of the arrow to it is at least this)

# ---- juke: swing left and right in front of their goalie, then shoot into the gap
JUKE_X = 27.0               # how far beside the middle it goes up the field ...
JUKE_Y = 57.0               # ... to this y
JUKE_UP_SLOW = 14.0         # cm before the end of the way up where it starts to slow down
JUKE_MEET = 48.0            # a robot this close ahead on the way up starts the first swing at once ...
JUKE_MEET_Y = 10.0          # ... if we are further up the field than this
JUKE_CROSS_UP = 0.3         # the drive across goes up the field this many cm for every cm sideways
JUKE_ACROSS = -18.0         # it ends at the latest this far past the middle (negative = before it)
JUKE_KEEP = 8.0             # gap it keeps from their goalie ...
JUKE_ROOM = 0.11            # ... plus this many s of our own speed
JUKE_BRAKE = 0.15           # s it needs to stop: it brakes when it would hit their goalie in this time ...
JUKE_BACK = 20.0            # ... by driving this far back
JUKE_STOP = 0.02            # s of our own speed the robot still travels before it stops
JUKE_SWING_SPD = 1.0        # first swing: speed ...
JUKE_SWING_TURN = 0.76      # ... turning speed ...
JUKE_SWING_BEND = 27.0      # ... and driving direction: degrees from where it faces, to the side it turns to
JUKE_CUT_SPD = 0.96         # the same three for the swing back to the goal
JUKE_CUT_TURN = 0.93
JUKE_CUT_BEND = 14.0
JUKE_SWING_SLOW = 0.74      # near the end of a swing it slows down to this part of its speed
JUKE_FACED = math.radians(40)   # a swing is done when the robot is this close to the heading it wants
JUKE_SWING_MAX = 1.2        # s one swing may take
JUKE_CROSS_MAX = 1.5        # s the drive across may take
JUKE_AHEAD = 5.5            # the drive across ends when a shot from this many cm further on ...
JUKE_GAP = -0.3             # ... has more room than this (cm, shot_margin) ...
JUKE_LEAD = 0.2             # ... with the opponents where they will be this many seconds later
JUKE_AGAIN = 1.8            # facing the goal with less room than this: once more, to the other side
JUKE_SHOT = 0.0             # room a shot must have to be kicked ...
JUKE_HOLD = 0.015           # ... for this many seconds
JUKE_V_TIME = 0.075         # s the speed of the held ball (and of the robot) is measured over


class StrikerStrategy:
    """The attacking robot."""

    def __init__(self):
        self.state = "WAIT"
        self.possession = None              # who has the ball: "us", "them" or None
        self.last_ball = (0.0, 0.0)         # where the ball was last ...
        self.seen_ball = None               # ... and where the camera really saw it last
        self.marking = None                 # where the opponent is that it marks. Our goalie is told
        self.hidden_at = -1e9               # when that opponent hid the ball last (-1e9 = long ago)
        self.shove_since = None             # when the contact with an opponent began. None = no contact
        self.shove_last = -1e9              # when there was contact last
        self.juke_step = None               # "UP", "SWING", "CROSS" or "CUT". None = no juke going on
        self.avoid = Avoider()
        self.box_guard = BoxGuard()
        self.kick_timer = KickTimer()
        self.mate_memory = MateMemory()
        self.rough = RoughFrame()           # works out a rough position from the goals it sees
        self.fallback = StrikerFallback()   # plays when it does not know where it is at all

    def reset(self):
        """The robot was paused."""
        self.fallback.reset()
        self.rough.reset()
        self.last_ball, self.seen_ball = (0.0, 0.0), None

    def update(self, world, mate):
        """Called every loop. mate = the goalie's last message (a dictionary, or None)."""
        self.look(world, mate)
        self.state = self.choose_state()
        if self.state != "JUKE":
            self.juke_step = None           # the next juke starts from the beginning
        action = self.play_state()
        action.kick = action.kick and self.kick_timer.ready(self.world)
        action.message = {"state": self.state, "marking": self.marking}
        self.box_guard.check(action, self.world.pose, {-1: self.our_box_limit(), 1: R - BOX_POKE}, brake=True)
        return action

    def our_box_limit(self):
        """How deep our centre may be in our own penalty area (negative = this far off it)."""
        if not self.goalie_on:
            return R - BOX_POKE
        beside_it = self.world.pose is not None and abs(self.world.pose.x) >= BOX_SIDE_X
        return field.PENALTY_W / 2 - BOX_SIDE_X if beside_it else -BOX_KEEP

    # ---- PART 1: what is going on?

    def look(self, world, mate):
        self.now = time.monotonic()
        self.mate = mate = self.mate_memory(mate)
        sure = world.pose is not None and world.pose.confident
        self.world = world = world if sure else self.rough.view(world, mate) or world
        self.lost = world.pose is None or not world.pose.confident      # we don't know where we are
        self.goalie_on = mate_active(mate)
        self.possession = possession(world, mate)
        self.marking = None
        if self.lost:
            return

        self.me = (world.pose.x, world.pose.y)
        self.compass = world.compass
        self.has_ball = world.ball_in_capture
        self.ball = world.ball_field                    # None = not seen
        if self.ball is None and self.has_ball:         # we hold it, but the camera does not see it
            self.ball = move(self.me, facing(self.compass), HELD_BALL)
        if self.ball is not None:
            self.last_ball = self.ball
            if world.ball_hidden is None:
                self.seen_ball = self.ball
        self.opponents = world.opponents
        self.robots = robot_centres(self.me, world.obstacles_field)
        self.shove_opponent = self.look_for_shove()
        self.mark_opponent = self.look_for_opponent_to_mark()

    def look_for_shove(self):
        """The opponent to push against, or None. We push once the contact has lasted SHOVE_AFTER."""
        if self.now - self.shove_last > SHOVE_LET_GO:
            self.shove_since = None
        world, ball = self.world, self.world.ball_robot
        ball_in_front = ball is not None and abs(ball[0]) <= SHOVE_BALL_X and 0.0 < ball[1] < SHOVE_BALL_Y
        ir_ahead = world.ball_hidden == "ir" and world.ir is not None and abs(world.ir - math.pi / 2) < SHOVE_IR
        if not (self.has_ball or ball_in_front or ir_ahead):
            return None
        opponent = self.opponent_against_us()
        if opponent is None:
            return None
        self.shove_last = self.now
        if self.shove_since is None:
            self.shove_since = self.now
        return opponent if self.now - self.shove_since >= SHOVE_AFTER else None

    def opponent_against_us(self):
        """The nearest opponent right in front of us with only the ball in between, or None. It must be up the field
        from us and not in its own penalty area."""
        reach = SHOVE_REACH + (SHOVE_KEEP if self.shove_since is not None else 0.0)
        touching = []
        for opponent in self.opponents:
            to_it = arrow_to(self.me, opponent)
            in_front = dot(to_it, facing(self.compass)) > SHOVE_COS and to_it[1] > SHOVE_MIN_UP
            if dist(opponent, self.me) < reach and in_front and not in_their_area(opponent):
                touching.append(opponent)
        return nearest_to(self.me, touching)

    def look_for_opponent_to_mark(self):
        """Where the opponent nearest to our goal will be when we get there, or None when it does not hide the ball."""
        world, mate = self.world, self.mate
        if world.ball_in_capture or world.ball_hidden == "hold" or (mate and mate.get("has ball")):
            return None
        others = [(opponent, speed) for opponent, speed in zip(self.opponents, world.opponent_vel)
                  if not self.maybe_our_goalie(opponent)]
        if not others:
            return None
        opponent, speed = min(others, key=lambda other: dist(other[0], OUR_GOAL))

        we_see_ball = world.ball_own_field is not None and world.ball_hidden is None
        if we_see_ball:         # only go on marking for a moment, while the ball is still at that opponent
            if self.now - self.hidden_at > MARK_KEEP or not ball_at(opponent, world.ball_own_field):
                return None
        else:
            if self.ball_is_elsewhere(opponent):
                return None
            self.hidden_at = self.now
        self.marking = [round(opponent[0]), round(opponent[1])]
        seconds = min(MARK_LEAD_MAX, dist(self.me, mark_spot(opponent)) / MARK_LEAD_SPEED)
        return move(opponent, speed, seconds)

    def ball_is_elsewhere(self, opponent):
        """True when something says that the ball we don't see is not at this opponent: the goalie's camera, or else the
        place where we saw it last, or else the IR sensors."""
        mate, ir = self.mate, self.world.ir
        if mate and mate.get("ball seen") and mate.get("ball"):
            return not ball_at(opponent, mate["ball"])
        if self.seen_ball is not None and went_out(self.seen_ball, self.opponents):
            return True
        return ir is not None and not ir_at(self.me, opponent, ir + self.compass)

    def maybe_our_goalie(self, robot):
        """True when this robot can be our own goalie: it is where the goalie says it is. When the goalie says nothing:
        it is in our penalty area."""
        if self.world.mate_pos is not None:
            return dist(robot, self.world.mate_pos) < 2 * R
        return self.goalie_on and field.partly_in_penalty(robot[0], robot[1], R, -1)

    # ---- PART 2: which state? The list is read from the top, and the first line that fits counts

    def choose_state(self):
        if self.lost:
            return "LOST"
        if self.shove_opponent is not None:
            return "SHOVE"
        if self.mark_opponent is not None:
            return "MARK"
        if self.ball is None:
            return "WAIT" if self.goalie_on else "DEFEND"
        if self.has_ball:
            return "SIDE_CARRY" if self.should_carry_up_side() else "JUKE"
        if self.past_line_and_stuck():
            return "WAIT"
        if self.at_edge():
            return "EDGE_PICKUP"
        if self.world.ball_hidden == "ir" and self.world.ring_since is not None:
            return "PRESS"
        return "CHASE"

    def should_carry_up_side(self):
        """True when we got the ball near a side line, until we are far enough up the field for the juke."""
        got_it_near_line = abs(self.ball[0]) > field.PLAY_W / 2 - SIDE_EDGE and self.juke_step is None
        return self.me[1] < SIDE_UNTIL_Y and (self.state == "SIDE_CARRY" or got_it_near_line)

    def past_line_and_stuck(self):
        """The ball is past the line and we can't reach it: the referee will put it on a neutral spot."""
        return not field.inside_play_area(self.ball[0], self.ball[1]) and not reachable(self.ball)

    def at_edge(self):
        """True when the ball lies on or over a line, or in a corner where chase() can't get to it."""
        ball = self.ball
        if dist(self.me, ball) > EDGE_RANGE or not reachable(ball):
            return False
        return edge_way(ball) != (0.0, 0.0) or dist(ball, clamp_in_field(ball)) > R - 1.0

    # ---- PART 3: what to do in each state

    def play_state(self):
        plays = {
            "LOST": self.lost_play,
            "DEFEND": self.defend,
            "WAIT": self.wait,
            "SHOVE": self.shove,
            "MARK": self.mark,
            "SIDE_CARRY": self.side_carry,
            "JUKE": self.juke,
            "EDGE_PICKUP": self.edge_pickup,
            "PRESS": self.press,
            "CHASE": self.chase,
        }
        play = plays[self.state]
        return play()

    def go_to(self, point, speed, heading, keep_off=None, **settings):
        """The Action for driving to a point, with the dribbler on. The point is changed first when the way there would
        break a rule. keep_off = gap to opponents in their penalty area (None = NO_CONTACT_GAP)."""
        protected = [opponent for opponent in self.opponents if in_their_area(opponent)]
        point = no_contact(self.me, point, protected, NO_CONTACT_GAP if keep_off is None else keep_off)
        if self.goalie_on:
            point = keep_out_of_our_box(self.me, point)
        return drive_to(self.me, point, speed, heading, dribbler=True, **settings)

    def lost_play(self):
        """We don't know where we are: strategy_fallback.py plays with what the camera sees."""
        target, heading, dribbler, kick, speed = self.fallback.update(self.world, self.goalie_on)
        return drive_to((0.0, 0.0), target, speed, heading, dribbler, kick)

    def defend(self):
        """No ball seen and our goalie is off: stand in front of our goal."""
        return drive_to(self.me, (0.0, field.OWN_GOAL_Y + DEFEND_DIST))

    def wait(self):
        """The ball is stuck or not seen: wait just below the neutral spot where it comes back."""
        me = self.me
        spot = nearest_neutral_spot(self.last_ball)
        place = (spot[0], spot[1] - WAIT_BELOW)
        speed = 1.0 if dist(me, place) > WAIT_FAST_DIST else None
        in_the_way = self.robots + [spot] if me[1] > spot[1] else self.robots
        place = self.avoid(me, place, in_the_way)
        if self.goalie_on:
            place = keep_out_of_our_box(me, place)
        return drive_to(me, place, speed)

    def shove(self):
        """An opponent is right against us: drive straight at it with all our power, facing it."""
        way = arrow_to(self.me, self.shove_opponent)
        point = clamp_in_field(move(self.me, way, 40.0))
        return self.go_to(point, 1.0, heading_for(way), base_speed=SHOVE_POWER * cfg.BASE_SPEED,
                          smooth=0.5)

    def mark(self):
        """An opponent hides the ball from us: stand right in front of it, on its way to our goal."""
        me, opponent = self.me, self.mark_opponent
        if dist(me, opponent) > AVOID_DIST + 10.0:
            place = self.avoid(me, mark_spot(opponent), self.robots)
        else:
            place = mark_path(me, opponent)
        if self.goalie_on:
            place = keep_out_of_our_box(me, place)
        return drive_to(me, place, 1.0, heading_to(me, opponent))

    def edge_pickup(self):
        """The ball lies at the edge of the field: straight onto it from the middle of the field, facing it."""
        me, ball = self.me, self.ball
        outwards = edge_way(ball)
        if outwards == (0.0, 0.0):          # in a corner, but on no line
            outwards = unit((sign_of(ball[0]), sign_of(ball[1])))
        place = clamp_in_field(move(ball, outwards, -(R - EDGE_PRESS)), OUT_MARGIN + EDGE_WALL_GAP)
        speed = EDGE_SPEED if dist(me, ball) < 25 else 0.9
        return self.go_to(around_ball(me, place, ball), speed, heading_to(me, ball))

    def press(self):
        """The ball is straight ahead and too close for the camera, but not touching yet: drive on slowly."""
        way = arrow_to(self.me, self.ball)
        return self.go_to(clamp_in_field(move(self.me, way, 8.0)), PRESS_SPEED, heading_for(way))

    def chase(self):
        """Come at the ball in a curve, so that we get behind it (between the ball and our goal)."""
        me, ball = self.me, self.ball
        distance = dist(me, ball)
        angle = -math.degrees(heading_to(me, ball))     # 0 = the ball is up the field from us, + = to the right
        if abs(angle) > CHASE_BEHIND_ANGLE and distance < CHASE_BEHIND_DIST:
            return self.go_past_ball()

        # face their goal while the ball is far away, and turn to the ball when it is close and ahead
        heading = 0.0
        if distance < CHASE_FACE_DIST and abs(angle) < CHASE_FACE_ANGLE:
            far_away = share(distance, 22, 50)
            straight_ahead = max(0.0, 1 - 1.5 * abs(angle) / 90)
            heading = math.radians(-angle) * (1 - far_away * straight_ahead)

        speed = 0.8 + 0.2 * share(distance, 30, 45)
        if distance < CHASE_SLOW_DIST:
            speed = CHASE_SLOW_SPEED
        way = facing(math.radians(-chase_angle(angle, distance)))
        action = self.go_to(clamp_in_field(move(me, way, 40.0)), speed, heading)
        action.dribbler = distance < CHASE_DRIBBLER_DIST and abs(angle) < CHASE_DRIBBLER_ANGLE
        return action

    def go_past_ball(self):
        """The ball is right behind us, on the side of our goal: go past it on one side first."""
        me, ball = self.me, self.ball
        side = sign_of(me[0] - ball[0]) if abs(me[0] - ball[0]) > 2.0 else sign_of(-ball[0])
        beside = (ball[0] + side * CHASE_BEHIND_GAP, ball[1])
        action = self.go_to(clamp_in_field(around_ball(me, beside, ball)), 1.0, 0.0)
        action.dribbler = False
        return action

    def side_carry(self):
        """We got the ball near a side line: up along that line, facing the wall, so that our body hides the ball."""
        side = sign_of(self.ball[0])
        place = (side * SIDE_X, self.me[1] + 40.0)
        return self.go_to(place, SIDE_SPEED, heading_for((side, 0.0)))

    # ---- the juke: four steps. It is the only state that remembers how far it got

    def juke(self):
        """We have the ball: swing left and right in front of their goalie and shoot into the gap.
             UP     go up the field on one side, facing the goal, until it is in front of their penalty area
             SWING  swing round to face across the field, without stopping
             CROSS  drive across until their goalie leaves a gap
             CUT    swing back to face that gap. No gap: SWING again, to the other side
        It kicks as soon as the shot is good, in every step."""
        if self.juke_step is None:
            self.start_juke_step("UP")
            self.ball_meter, self.own_meter = SpeedMeter(), SpeedMeter()
            self.shot_good_since = None

        # the ball in our dribbler, how fast it moves with us, and the other robots
        self.held_ball = move(self.me, facing(self.compass), HELD_BALL)
        self.held_speed = self.ball_meter.update(self.held_ball, self.now)
        self.own_speed = self.own_meter.update(self.me, self.now)
        self.moving = list(zip(self.opponents, self.world.opponent_vel))
        self.juke_gap = JUKE_KEEP + math.hypot(*self.held_speed) * JUKE_ROOM

        next_step = self.next_juke_step()
        if next_step is not None:
            self.start_juke_step(next_step)
        self.state = "JUKE " + self.juke_step
        steps = {"UP": self.juke_up, "SWING": self.juke_swing, "CROSS": self.juke_cross, "CUT": self.juke_cut}
        action = steps[self.juke_step]()
        action.kick = self.shot_is_good()
        return action

    def start_juke_step(self, step):
        if step in ("UP", "SWING"):
            self.juke_side = sign_of(self.me[0])    # the side it goes up on and drives away from: 1 = right, -1 = left
        self.juke_step = step
        self.juke_step_since = self.now

    def next_juke_step(self):
        """The step to go on with, or None when this step is not done yet."""
        seconds = self.now - self.juke_step_since
        if self.juke_step == "UP":
            to_go = JUKE_Y - self.me[1]
            if self.held_speed[1] * JUKE_STOP >= to_go or self.robot_close_ahead():
                return "SWING"
        elif self.juke_step == "SWING":
            if abs(angle_diff(self.heading_across(), self.compass)) < JUKE_FACED or seconds > JUKE_SWING_MAX:
                return "CROSS"
        elif self.juke_step == "CROSS":
            soon = move(self.held_ball, facing(self.compass), JUKE_AHEAD)
            _, margin = gap_aim(soon, self.moving, JUKE_LEAD)
            if self.to_go_across() <= 0 or margin > JUKE_GAP or seconds > JUKE_CROSS_MAX:
                return "CUT"
        elif self.juke_step == "CUT":
            aim, margin = gap_aim(self.held_ball, self.moving, 0.1)
            faces_goal = abs(angle_diff(heading_to(self.held_ball, aim), self.compass)) < JUKE_FACED
            if (faces_goal and margin < JUKE_AGAIN) or seconds > JUKE_SWING_MAX:
                return "SWING"
        return None

    def juke_up(self):
        speed = clamp((JUKE_Y - self.me[1]) / JUKE_UP_SLOW, 0.4, 1.0)
        aim, _ = best_aim(self.me, self.robots)
        place = self.avoid(self.me, (self.juke_side * JUKE_X, JUKE_Y), self.robots)
        return self.juke_to(place, speed, heading_to(self.me, aim))

    def juke_swing(self):
        return self.swing(self.heading_across(), JUKE_SWING_SPD, JUKE_SWING_TURN, JUKE_SWING_BEND)

    def juke_cross(self):
        further = self.to_go_across() + 25.0
        place = (self.me[0] - self.juke_side * further, max(self.me[1], JUKE_Y) + JUKE_CROSS_UP * further)
        place = self.avoid(self.me, place, self.robots)
        return self.juke_to(place, 1.0, heading_to(self.me, place))

    def juke_cut(self):
        aim, _ = gap_aim(self.held_ball, self.moving, 0.1)
        return self.swing(heading_to(self.held_ball, aim), JUKE_CUT_SPD, JUKE_CUT_TURN, JUKE_CUT_BEND)

    def swing(self, heading, speed, turn, bend):
        """Turn to the heading while driving. The robot drives bend degrees away from where it faces, to the side it
        turns to. Near the end it gets slower."""
        to_turn = angle_diff(heading, self.compass)
        side = sign_of(to_turn)
        part = clamp(abs(to_turn), JUKE_SWING_SLOW, 1.0)
        way = facing(self.compass + side * math.radians(bend))
        return self.juke_to(move(self.me, way, 40.0), speed * part, self.compass + side * part, turn_max=turn)

    def juke_to(self, point, speed, heading, **settings):
        """go_to for the juke: brakes when we come at their goalie too fast to stop in time."""
        way = (point[0] - self.me[0], point[1] - self.me[1])
        for opponent, its_speed in self.moving:
            if not in_their_area(opponent):
                continue
            to_it = arrow_to(self.me, opponent)
            closing = dot((self.own_speed[0] - its_speed[0], self.own_speed[1] - its_speed[1]), to_it)
            towards = dot(way, to_it) + JUKE_BACK
            room_left = max(dist(self.me, opponent) - 2 * R - JUKE_KEEP, 0.0)
            if towards > 0 and closing * JUKE_BRAKE > room_left:
                way = move(way, to_it, -towards)
        return self.go_to(clamp_in_field(move(self.me, way, 1.0)), speed, heading, self.juke_gap, **settings)

    def heading_across(self):
        """The heading for the drive across the field."""
        return heading_for((-self.juke_side, JUKE_CROSS_UP))

    def to_go_across(self):
        """How many cm the drive across may still go."""
        x_when_stopped = self.me[0] + self.held_speed[0] * JUKE_STOP
        return self.juke_side * x_when_stopped + JUKE_ACROSS

    def robot_close_ahead(self):
        """True when an opponent is close in front of us on the way up."""
        ahead = facing(self.compass)
        return self.me[1] > JUKE_MEET_Y and any(
            dist(self.me, opponent) < JUKE_MEET and dot(arrow_to(self.me, opponent), ahead) > 0.5
            for opponent in self.opponents)

    def shot_is_good(self):
        """True when a kick right now goes into the goal past every opponent, and has done so for JUKE_HOLD seconds. The
        ball flies with the speed it has in the dribbler plus the speed of the kick."""
        ball, speed, ahead = self.held_ball, self.held_speed, facing(self.compass)
        shot = (speed[0] + ahead[0] * KICK_V, speed[1] + ahead[1] * KICK_V)
        good = False
        if shot[1] > 50.0:          # it flies up the field
            crosses_line_at = ball[0] + shot[0] * (field.ATTACK_GOAL_Y - ball[1]) / shot[1]
            between_posts = abs(crosses_line_at) < field.GOAL_W / 2 - cfg.BALL_RADIUS - 2.0
            good = between_posts and shot_margin(ball, shot, self.moving) > JUKE_SHOT
        if not good:
            self.shot_good_since = None
            return False
        if self.shot_good_since is None:
            self.shot_good_since = self.now
        return self.now - self.shot_good_since >= JUKE_HOLD


# ======== 5. BoxGuard: off the pushing lines and the walls

BRAKE_TIME = 0.08           # driving towards a penalty area the striker stops this many s of its own speed earlier ...
BRAKE_MAX = 6.0             # ... but at most this many cm
BRAKE_WINDOW = 0.15         # s the robot's speed is measured over
BOX_DETOUR = 10.0           # stuck at the edge of an area: drive this far up (or down) the field instead
WALL_FAST = 60.0            # driving at a wall faster than this (cm/s) ...
WALL_STOP = 0.13            # ... it brakes when it would be at the wall in this many seconds


class BoxGuard:
    """Changes an Action so that the robot stays out of the penalty areas and off the walls."""

    def __init__(self):
        self.poses = []             # [(time, x, y), ...] over the last BRAKE_WINDOW: to work out our speed
        self.speed = (0.0, 0.0)

    def check(self, action, pose, limits, brake=False):
        """Changes the action. limits = how deep our centre may be in each penalty area: {-1: in ours, 1: in theirs}.
        brake = also stop earlier the faster the robot drives at an area."""
        way = move((0.0, 0.0), facing(action.direction), action.distance)
        way = self.allowed_way(way, pose, limits, brake)
        action.direction, action.distance = heading_for(way), math.hypot(way[0], way[1])

    def allowed_way(self, way, pose, limits, brake=False):
        """The way to drive (as seen from the robot), changed so that it is allowed."""
        if pose is None or not pose.confident:
            self.poses = []
            return way
        self.measure_speed(pose)
        me = (pose.x, pose.y)
        way = wall_brake(me, way, self.speed)
        unsure = max(0.0, pose.std - cfg.PRECISE_STD)       # keep further away when the position is less exact
        limits = {area: limit - unsure for area, limit in limits.items()}
        stop_early = min(BRAKE_MAX, math.hypot(*self.speed) * BRAKE_TIME) if brake else 0.0
        target = box_guard(me, (me[0] + way[0], me[1] + way[1]), limits, stop_early)
        return (target[0] - me[0], target[1] - me[1])

    def measure_speed(self, pose):
        now = time.monotonic()
        self.poses.append((now, pose.x, pose.y))
        while len(self.poses) > 2 and now - self.poses[1][0] >= BRAKE_WINDOW:
            self.poses.pop(0)
        then, x, y = self.poses[0]
        if now - then >= BRAKE_WINDOW * 0.5:
            self.speed = ((pose.x - x) / (now - then), (pose.y - y) / (now - then))


def box_guard(me, target, limits, brake=0.0):
    """The target, changed so that the robot's centre goes no deeper into a penalty area than allowed.
    limits = {-1: how deep in ours, 1: how deep in theirs}. brake = stop this many cm earlier."""
    too_deep, area = too_deep_in_box(me, limits)
    if too_deep > 0:                        # we are too deep already: straight out
        return move(me, box_out_way(me, area), too_deep + 8.0)

    target = list(target)
    for _ in range(3):                      # the target is too deep: move it out
        too_deep, area = too_deep_in_box(target, limits)
        if too_deep <= 0:
            break
        target = move(target, box_out_way(target, area), too_deep + 0.5)

    depth_now = {area: field.penalty_depth(me[0], me[1], area) for area in limits}

    def not_allowed(point):
        for area, limit in limits.items():
            depth = field.penalty_depth(point[0], point[1], area)
            going_deeper = depth > depth_now[area] + 0.5
            if depth - limit + (brake if going_deeper else 0.0) > 0:
                return True
        return False

    # walk along the way cm by cm, and stop at the last place that is allowed
    steps = int(dist(me, target))
    last = me
    for step in range(1, steps + 1):
        place = [me[0] + (target[0] - me[0]) * step / steps, me[1] + (target[1] - me[1]) * step / steps]
        if not_allowed(place):
            if dist(last, me) < 2.0:        # we can't go this way at all: away from that area along the field
                _, area = too_deep_in_box(place, limits)
                return [me[0], me[1] - area * BOX_DETOUR]
            return last
        last = place
    return target


def box_out_way(point, area):
    """The unit arrow that leads out of the penalty area the shortest way."""
    step = 0.5
    deeper_x = (field.penalty_depth(point[0] + step, point[1], area)
                - field.penalty_depth(point[0] - step, point[1], area))
    deeper_y = (field.penalty_depth(point[0], point[1] + step, area)
                - field.penalty_depth(point[0], point[1] - step, area))
    way = unit((-deeper_x, -deeper_y))
    return way if way != (0.0, 0.0) else (0.0, float(-area))


def too_deep_in_box(point, limits):
    """(cm, area): how much deeper the point is in a penalty area than its limit allows, for the worse of the two
    areas. Negative = it is allowed."""
    area = max(limits, key=lambda a: field.penalty_depth(point[0], point[1], a) - limits[a])
    return field.penalty_depth(point[0], point[1], area) - limits[area], area


def wall_brake(me, way, speed):
    """The way to drive (as seen from the robot), but back from a wall that we drive at too fast to stop in time."""
    way = list(way)
    for i, wall in enumerate((field.WALL_W / 2, field.WALL_L / 2)):         # i = 0: side walls, 1: end walls
        side = math.copysign(1.0, me[i])
        place_soon = side * (me[i] + speed[i] * WALL_STOP)
        if side * speed[i] > WALL_FAST and place_soon > wall - R - field.WALL_GAP:
            way[i] = -side * 20.0
    return way


# ======== 6. Tools

# ---- places on the field

def clamp_in_field(point, margin=FIELD_MARGIN):
    """The point, moved so that it is at least margin cm inside the edge of the field."""
    half_width = field.PLAY_W / 2 - margin
    half_length = field.PLAY_L / 2 - margin
    return [clamp(point[0], -half_width, half_width), clamp(point[1], -half_length, half_length)]


def sign_of(number):
    """1.0 for a positive number (and for 0), -1.0 for a negative one: which side of the field something is on."""
    return math.copysign(1.0, number or 1.0)


def nearest_neutral_spot(ball):
    """The neutral spot nearest to the ball: where the referee puts the ball when it is stuck there."""
    return min(field.NEUTRAL_SPOTS, key=lambda spot: dist(spot, ball))


def in_their_area(point):
    """True when a robot at the point is at least partly in their penalty area."""
    return field.partly_in_penalty(point[0], point[1], R, 1)


def reachable(ball):
    """True when the robot can touch the ball from where it may drive (not when the ball is stuck in a corner)."""
    return dist(ball, clamp_in_field(ball, OUT_MARGIN)) < HELD_BALL - REACH_SLACK


def edge_way(ball):
    """The arrow outwards when the ball lies on or over a line, else (0, 0). The line in front of a goal does not
    count."""
    on_line = cfg.BALL_RADIUS + field.LINE_W
    over_side_line = abs(ball[0]) > field.PLAY_W / 2 - on_line
    over_base_line = abs(ball[1]) > field.PLAY_L / 2 - on_line and abs(ball[0]) > field.GOAL_W / 2
    return unit((sign_of(ball[0]) if over_side_line else 0.0, sign_of(ball[1]) if over_base_line else 0.0))


def went_out(ball, opponents):
    """True when the ball was last seen in a goal, or past a line with no opponent at it."""
    if abs(ball[0]) < field.GOAL_W / 2 and abs(ball[1]) > field.ATTACK_GOAL_Y:
        return True
    past_line = not field.inside_play_area(ball[0], ball[1])
    return past_line and not any(ball_at(opponent, ball) for opponent in opponents)


def guard_spot(point, furthest, gap):
    """Where the goalie stands to guard our goal against a ball at the point: on the line that is equally far (in angle)
    from both posts, GUARD_COVER of the way out, at most furthest cm from our goal line and at least gap cm from the
    point. For a point right in front of our goal: on the line to the middle of the goal."""
    up = point[1] - field.OWN_GOAL_Y
    x_max = field.PENALTY_W / 2 - R
    if up <= GOALIE_LINE_D + R and abs(point[0]) <= field.GOAL_W / 2:
        spot = move(OUR_GOAL, arrow_to(OUR_GOAL, point), GOALIE_LINE_D)
        return [clamp(spot[0], -x_max, x_max), max(spot[1], field.OWN_GOAL_Y + R + 3)]
    half = field.GOAL_W / 2 - cfg.BALL_RADIUS
    to_left_post, to_right_post = unit((-half - point[0], -up)), unit((half - point[0], -up))
    middle = unit((to_left_post[0] + to_right_post[0], to_left_post[1] + to_right_post[1]))
    out = max(GOALIE_LINE_D, min(GUARD_COVER * up, furthest, up - R - gap))
    way_to_go = (up - out) / max(-middle[1], 1e-3)
    return [clamp(point[0] + middle[0] * way_to_go, -x_max, x_max), field.OWN_GOAL_Y + out]


def keep_out_of_our_box(me, target):
    """The target, moved off our own penalty area: BOX_KEEP in front of it, or BOX_SIDE_X beside it, going round its
    corner."""
    front = field.OWN_GOAL_Y + field.PENALTY_D + BOX_KEEP
    if target[1] >= front:
        return target
    we_are_beside_it = abs(me[0]) >= BOX_SIDE_X and me[0] * target[0] > 0
    if abs(target[0]) >= BOX_SIDE_X:            # the target is beside the area: go round the corner first
        return target if we_are_beside_it else [math.copysign(BOX_SIDE_X + 3.0, target[0]), front]
    if we_are_beside_it and me[1] < front - 3.0:
        return [math.copysign(BOX_SIDE_X, me[0]), target[1]]
    return [target[0], front]


# ---- the ball: who has it, how to get to it

KICK_SETTLE = 0.1           # s the ball must have been in the dribbler before the robot kicks
REACH_SLACK = 2.0           # a ball counts as reachable when the robot can press at least this far into it
OPP_ON_BALL = 12.0          # an opponent has the ball when its edge is closer to it than this
CONTEST_DIST = 8.0          # somebody is right at the ball when their edge is closer to it than this
CATCH_SPEED_MIN = 0.3       # speed right at the ball (1 = full speed) ...
CATCH_SPEED_PER_CM = 0.015  # ... and how much faster for every cm it is still away
BEHIND_DIST = R + 12.0      # the goalie lines up this far behind the ball to push it
ORBIT_DIST = R + 14.0       # it goes round the ball at this distance
ALIGN_TOL = 6.0             # it is lined up when it is at most this far beside the pushing line ...
ALIGN_TOL_PER_CM = 0.2      # ... plus this much for every cm it is behind the ball
PUSH_DIST = 25.0            # when it is lined up it drives to a point this far past the ball


def carrier(ball, opponents):
    """The opponent that has the ball, or None."""
    nearest = nearest_to(ball, opponents)
    if nearest is not None and dist(nearest, ball) < R + OPP_ON_BALL:
        return nearest
    return None


def ball_at(opponent, ball):
    """True when the opponent can have the ball."""
    return dist(opponent, ball) < HELD_BALL + OPP_ON_BALL


class KickTimer:
    """Lets a kick happen only once the ball has been in the dribbler for KICK_SETTLE seconds."""

    def __init__(self):
        self.got_it_at = None

    def ready(self, world):
        now = time.monotonic()
        if not world.ball_in_capture:
            self.got_it_at = None
            return False
        if self.got_it_at is None:
            self.got_it_at = now
        return now - self.got_it_at >= KICK_SETTLE


def possession(world, mate):
    """Who has the ball: "us", "them" or None (nobody)."""
    if world.ball_in_capture or (mate and mate.get("has ball")):
        return "us"
    if world.ball_field is not None and carrier(world.ball_field, world.opponents) is not None:
        return "them"
    return None


def contested(ball, robots):
    """True when a robot is right at the ball."""
    return any(dist(robot, ball) < CONTEST_DIST + R for robot in robots)


def catch_speed(me, ball):
    """Speed for driving up to the ball: slower the closer we are."""
    gap = max(0.0, dist(me, ball) - R)
    return min(1.0, CATCH_SPEED_MIN + CATCH_SPEED_PER_CM * gap)


def arrive_speed(me, target, slow_from):
    """Speed (0.1 to 1) for stopping at the target: slower and slower from slow_from cm before it."""
    return clamp(dist(me, target) / slow_from, 0.1, 1.0)


def around_ball(me, target, ball):
    """The target, or a waypoint beside the ball when the straight way to the target would hit the ball."""
    keep = R + cfg.BALL_RADIUS + 3
    gap, along = dist_to_segment(ball, me, target)
    way_misses_ball = gap >= keep or along <= 0.0 or along >= 1.0
    if way_misses_ball or dist(me, ball) < keep:
        return target
    left = left_of(arrow_to(me, target))
    best, best_length = target, None
    for side in (1.0, -1.0):
        waypoint = move(ball, left, side * (keep + 3))
        if not field.inside_play_area(waypoint[0], waypoint[1], OUT_MARGIN):
            continue
        length = dist(me, waypoint) + dist(waypoint, target)
        if best_length is None or length < best_length:
            best, best_length = waypoint, length
    return best


def approach(me, ball, aim):
    """Gets behind the ball and pushes it towards aim. Gives (target, heading, step). The step is:
      "orbit"    we are beside or in front of the ball: go round it
      "line up"  we are behind the ball, but too far to the side: go to the place right behind it
      "push"     we are lined up: drive through the ball"""
    push_way = arrow_to(ball, aim)
    sideways = left_of(push_way)
    from_ball = (me[0] - ball[0], me[1] - ball[1])
    along = dot(from_ball, push_way)            # negative = we are behind the ball
    beside = dot(from_ball, sideways)
    heading = heading_for(push_way)
    behind = move(ball, push_way, -BEHIND_DIST)
    lined_up = abs(beside) <= ALIGN_TOL + ALIGN_TOL_PER_CM * (-along)

    way_hits_ball = not lined_up and dist_to_segment(ball, me, behind)[0] < R + cfg.BALL_RADIUS + 3
    if along > -R * 0.6 or way_hits_ball:
        near_side = 1.0 if beside >= 0 else -1.0
        for side in (near_side, -near_side):
            # beside the ball by ORBIT_DIST, and a bit behind it
            waypoint = [ball[0] - push_way[0] * ORBIT_DIST * 0.3 + sideways[0] * side * ORBIT_DIST,
                        ball[1] - push_way[1] * ORBIT_DIST * 0.3 + sideways[1] * side * ORBIT_DIST]
            if field.inside_play_area(waypoint[0], waypoint[1], OUT_MARGIN):
                break
        return clamp_in_field(waypoint, OUT_MARGIN), heading, "orbit"
    if not lined_up:
        return clamp_in_field(behind, OUT_MARGIN), heading, "line up"
    return move(ball, push_way, PUSH_DIST), heading, "push"


def clear_aim(ball):
    """Where to push a free ball that is near our goal: up along the side line, or up the field from the middle."""
    if abs(ball[0]) > CLEAR_OUT_X:
        return (math.copysign(field.PLAY_W / 2, ball[0]), ball[1] + 60.0)
    away = arrow_to(OUR_GOAL, ball)
    away = unit((away[0], away[1] + 1.0))
    return move(ball, away, 100.0)


def knock_out_aim(ball, me):
    """Where to push the ball in a tackle: to the side line. Near the middle: the side the ball is on from us."""
    if abs(ball[0]) < 10:
        side = math.copysign(1.0, ball[0] - me[0])
    else:
        side = math.copysign(1.0, ball[0])
    return (side * field.PLAY_W / 2, ball[1] + CHALLENGE_UP)


def chase_angle(angle, distance):
    """The direction to drive for coming at the ball in a curve. angle and distance say where the ball is, and the
    answer is an angle of the same kind (degrees, 0 = up the field, + = to the right). Far from the ball: straight at
    it. The closer we are, the more we steer past the ball, so that we curve round it."""
    def soften(x, wide=76.0):
        """Makes small angles much smaller and leaves big ones about the same."""
        return x * (1 - 1 / (1 + abs(x / wide) ** 3))

    further_round = clamp(angle * CHASE_EXAGGERATE, -180.0, 180.0)
    way = angle + (further_round - angle) * share(distance, 90.0, 20.0)
    softened = 180.0 * soften(way) / soften(180.0)
    way = way + (softened - way) * share(distance, 50.0, 20.0)

    # the ball is beside us: along the circle with radius ORBIT_DIST round the ball
    if distance <= ORBIT_DIST:
        along_circle = angle + sign_of(angle) * 90.0
    else:
        along_circle = angle + sign_of(angle) * math.degrees(math.asin(ORBIT_DIST / distance))
    turn_to_circle = (along_circle - way + 180.0) % 360.0 - 180.0
    return way + share(abs(angle), CHASE_CIRCLE_FROM, CHASE_CIRCLE_FULL) * turn_to_circle


# ---- other robots

AVOID_DIST = 2 * R + 8.0    # a robot whose centre is closer than this to our path is in the way
SAME_WAY_BONUS = 15.0       # going on round the same side counts as this many cm shorter


def robot_centres(me, obstacles):
    """The centres of the robots we see. The camera gives the edge that is nearest to us, so the centre is R further."""
    centres = []
    for near_edge, _ in obstacles:
        centre = move(near_edge, arrow_to(me, near_edge), R)
        centres.append((centre[0], centre[1]))
    return centres


def nearest_to(point, robots):
    """The robot nearest to the point, or None when there are no robots."""
    return min(robots, key=lambda robot: dist(robot, point), default=None)


def room_on(start, end, robots):
    """The room of the straight line from start to end: cm between it and the edge of the nearest robot (100 if there
    are no robots). Above 0 = a ball or robot centre on that line misses them all."""
    return min((dist_to_segment(robot, start, end)[0] - R for robot in robots), default=100.0)


def shover(me, ball, robots):
    """The robot that pushes against us while we are at the ball, or None."""
    if dist(me, ball) > R + cfg.BALL_RADIUS + 6:
        return None
    ball_direction = math.atan2(ball[1] - me[1], ball[0] - me[0])
    for robot in robots:
        if dist(robot, me) > 2 * R + PUSHBACK_GAP:
            continue
        direction = math.atan2(robot[1] - me[1], robot[0] - me[0])
        same_side_as_ball = abs(angle_diff(direction, ball_direction)) < PUSHBACK_ANGLE
        not_behind_us = robot[1] - me[1] > -0.3 * dist(robot, me)
        if same_side_as_ball and not_behind_us:
            return robot
    return None


def no_contact(me, target, robots, gap):
    """The target, changed so that we do not drive towards any of these robots that is closer to us than gap (cm between
    the two robots). Driving past them stays possible."""
    way = (target[0] - me[0], target[1] - me[1])
    for robot in robots:
        distance = dist(robot, me)
        if not 1e-6 < distance < 2 * R + gap:
            continue
        to_it = ((robot[0] - me[0]) / distance, (robot[1] - me[1]) / distance)
        towards = dot(way, to_it)
        if towards > 0:
            way = (way[0] - towards * to_it[0], way[1] - towards * to_it[1])
    return [me[0] + way[0], me[1] + way[1]]


def path_blocked(start, end, robots, ignore_near=None):
    """The first robot in the way when we drive from start to end, or None when the way is free.
    Robots close to the point ignore_near do not count."""
    first, first_at = None, None
    for robot in robots:
        if ignore_near is not None and dist(robot, ignore_near) < 15 + R:
            continue
        gap, along = dist_to_segment(robot, start, end)
        passes_it_right_at_the_start = along * dist(start, end) < 2 * R
        touching_it = dist(start, robot) <= 2 * R + 2
        if passes_it_right_at_the_start and not touching_it:
            continue
        in_the_way = gap < AVOID_DIST and 0 < along < 1
        if in_the_way and (first is None or along < first_at):
            first, first_at = robot, along
    return first


class Avoider:
    """Call it like a function: avoid(me, target, robots). It gives back the target when the way there is free, or else
    a waypoint: a point beside the robot in the way, which we drive to first. It is asked again every tick, so as soon
    as we are past that robot it gives the target itself."""

    def __init__(self):
        self.waypoint = None        # the waypoint of the last tick
        self.obstacle = None        # the robot we are going round, and which side of it (1 or -1)
        self.side = 1.0

    def __call__(self, me, target, robots, ignore_near=None):
        in_the_way = path_blocked(me, target, robots, ignore_near)
        if in_the_way is None:
            self.waypoint = None
            self.obstacle = None
            return target

        robots = [robot for robot in robots if ignore_near is None or dist(robot, ignore_near) >= 15 + R]
        self.waypoint = self.shortest_way_round(me, target, robots)
        if self.waypoint is not None:
            return clamp_in_field(self.waypoint, OUT_MARGIN)
        return self.squeeze_past(me, target, in_the_way)

    def shortest_way_round(self, me, target, robots):
        """Tries two waypoints on each side of every robot. The best is the shortest way me -> waypoint -> target
        that is free all the way. None when there is none."""
        best, best_length = None, None
        for robot in robots:
            for waypoint in (self.beside_target_line(robot, target, 1.0), self.beside_target_line(robot, target, -1.0),
                             self.beside_robot(robot, me, 1.0), self.beside_robot(robot, me, -1.0)):
                if waypoint is None or not field.inside_play_area(waypoint[0], waypoint[1], OUT_MARGIN):
                    continue
                if path_blocked(me, waypoint, robots) is not None or path_blocked(waypoint, target, robots) is not None:
                    continue
                length = dist(me, waypoint) + dist(waypoint, target)
                if self.waypoint is not None and dist(waypoint, self.waypoint) < 10:
                    length -= SAME_WAY_BONUS
                if best_length is None or length < best_length:
                    best, best_length = waypoint, length
        return best

    @staticmethod
    def beside_target_line(robot, target, side):
        """The point beside the robot from which the way to the target just misses it. None if the target is too close
        to the robot. side = 1: left of the line from the robot to the target, -1: right of it."""
        to_target = arrow_to(robot, target)
        distance = dist(robot, target)
        keep = AVOID_DIST + 3
        if distance <= keep + 1:
            return None
        sideways = min(keep * distance / math.sqrt(distance * distance - keep * keep), 80.0)
        return move(robot, left_of(to_target), side * sideways)

    @staticmethod
    def beside_robot(robot, me, side):
        """The point right beside the robot as we see it. side = 1: on its left, -1: on its right."""
        return move(robot, left_of(arrow_to(me, robot)), side * (AVOID_DIST + 3))

    def squeeze_past(self, me, target, robot):
        """No free way round: go to the point beside the robot on the side we are already on."""
        left = left_of(arrow_to(robot, target))
        if self.obstacle is None or dist(robot, self.obstacle) > 20:        # a new robot in the way: choose the side
            from_robot = (me[0] - robot[0], me[1] - robot[1])
            self.side = 1.0 if dot(from_robot, left) >= 0 else -1.0
        self.obstacle = robot
        waypoint = (self.beside_target_line(robot, target, self.side)
                    or move(robot, left, self.side * (AVOID_DIST + 3)))
        if not field.inside_play_area(waypoint[0], waypoint[1], OUT_MARGIN):       # outside the field: the other side
            self.side = -self.side
            waypoint = [2 * robot[0] - waypoint[0], 2 * robot[1] - waypoint[1]]
        return clamp_in_field(waypoint, OUT_MARGIN)


# ---- marking an opponent that hides the ball

def mark_spot(opponent):
    """The place right in front of the opponent, on its way to our goal."""
    return move(opponent, arrow_to(opponent, OUR_GOAL), 2 * R + MARK_GAP)


def mark_path(me, opponent):
    """Where to drive to mark the opponent: its mark_spot, or, while we are not on that side of it yet, the next point
    on a circle round it."""
    goal_side = math.atan2(field.OWN_GOAL_Y - opponent[1], -opponent[0])
    our_side = math.atan2(me[1] - opponent[1], me[0] - opponent[0])
    turn = angle_diff(goal_side, our_side)
    if abs(turn) <= MARK_ROUND:
        return mark_spot(opponent)
    shorter = math.copysign(1.0, turn)
    for side in (shorter, -shorter):
        angle = our_side + side * MARK_ROUND
        point = move(opponent, (math.cos(angle), math.sin(angle)), 2 * R + MARK_ROUND_GAP)
        if field.inside_play_area(point[0], point[1], OUT_MARGIN):
            return point
    return mark_spot(opponent)


def ir_at(me, opponent, ir):
    """True when the IR sensors point to a ball that this opponent holds. ir = the direction to the ball (radians,
    0 = to the right on the field, + = turned left)."""
    direction = math.atan2(opponent[1] - me[1], opponent[0] - me[0])
    ball_beside_it = math.asin(min(1.0, (R + 2 * cfg.BALL_RADIUS) / max(dist(me, opponent), 1e-6)))
    return abs(angle_diff(ir, direction)) < ball_beside_it + MARK_IR_NOISE


# ---- shooting

AIM_POINTS = 7              # how many points across the goal mouth are tried
AIM_MARGIN = 5.0            # they stay this far inside the posts (plus the ball's radius)
KICK_V = 250.0              # TUNE: cm/s a kick adds to the ball
SHOT_REACT = 0.07           # s before an opponent starts moving to block a shot
SHOT_OPP_V = 65.0           # cm/s it then moves at
SHOT_OPP_VEL = 0.75         # the part of its measured speed that is believed


def points_across_goal():
    """Points spread evenly across the mouth of their goal, from left to right. A ball aimed at them passes the posts
    with AIM_MARGIN cm to spare."""
    half = field.GOAL_W / 2 - cfg.BALL_RADIUS - AIM_MARGIN
    return [(-half + 2 * half * i / (AIM_POINTS - 1), field.ATTACK_GOAL_Y) for i in range(AIM_POINTS)]


def best_aim(start, robots):
    """(aim, room): the point of their goal with the most room for a shot from start. More than 40 cm of room is not
    better, and points nearer to the middle win when it is close."""
    best, best_score, best_room = THEIR_GOAL, -1e9, -1e9
    for aim in points_across_goal():
        room = room_on(start, aim, robots)
        score = min(room, 40.0) - 0.05 * abs(aim[0])
        if score > best_score:
            best, best_score, best_room = aim, score, room
    return best, best_room


def shot_margin(ball, shot, opponents, lead=0.0):
    """cm by which a ball kicked from ball misses every opponent. Negative = it gets blocked.
    shot = the arrow the ball flies along, as long as its speed (cm/s). opponents = [(position, speed arrow), ...].
    Each opponent goes on moving for lead + SHOT_REACT seconds, then it goes towards the shot at SHOT_OPP_V."""
    speed = math.hypot(shot[0], shot[1])
    way = (shot[0] / speed, shot[1] / speed)
    smallest = 100.0
    for position, its_speed in opponents:
        seconds = (lead + SHOT_REACT) * SHOT_OPP_VEL
        from_ball = (position[0] + its_speed[0] * seconds - ball[0], position[1] + its_speed[1] * seconds - ball[1])
        along = dot(from_ball, way)
        if along >= 0:                  # the ball comes past it
            it_can_move = max(0.0, along / speed - SHOT_REACT) * SHOT_OPP_V
            beside = abs(from_ball[0] * way[1] - from_ball[1] * way[0])
            smallest = min(smallest, beside - R - cfg.BALL_RADIUS - it_can_move)
    return smallest


def gap_aim(ball, opponents, lead):
    """(aim, margin): the point of their goal with the biggest shot_margin from the ball."""
    best, best_margin = None, None
    for aim in points_across_goal():
        way = arrow_to(ball, aim)
        margin = shot_margin(ball, (way[0] * KICK_V, way[1] * KICK_V), opponents, lead)
        if best is None or margin > best_margin:
            best, best_margin = aim, margin
    return best, best_margin


class SpeedMeter:
    """Works out how fast something moves from where it was JUKE_V_TIME seconds ago."""

    def __init__(self):
        self.places = []            # [(time, place), ...], oldest first

    def update(self, place, now):
        """Call it every tick with the place where it is now. Gives the speed arrow in cm/s."""
        self.places = [(t, old) for t, old in self.places if 0 < now - t < JUKE_V_TIME] + [(now, place)]
        old_time, old_place = self.places[0]
        seconds = max(now - old_time, 0.05)
        return ((place[0] - old_place[0]) / seconds, (place[1] - old_place[1]) / seconds)


# ---- our other robot

MATE_GRACE = 10.0           # s without a message before the other robot counts as switched off


def mate_active(mate):
    """True when the teammate is on and playing."""
    return bool(mate) and mate.get("bot active") == 1


class MateMemory:
    """Call it with the teammate's newest message (None = nothing came in). When messages stop, the teammate still
    counts as playing for MATE_GRACE seconds."""

    def __init__(self):
        self.on_at = -1e9           # when it last said that it is playing

    def __call__(self, mate):
        now = time.monotonic()
        if mate:
            if mate.get("bot active") == 1:
                self.on_at = now
            return mate
        if now - self.on_at < MATE_GRACE:
            return {"bot active": 1}
        return mate
