"""Small maths helpers that every other file uses.

Contents:
  1. Angles
  2. Points and arrows on the field (used mostly by the strategies)
  3. Rotating points
  4. Small tools: other_goal, Hysteresis, PointTracker, HeadingFilter

How positions and directions are written everywhere in the robot code:
  - A POINT is (x, y) in cm. p[0] is x (+ = right) and p[1] is y (+ = towards the goal we attack).
  - An ARROW is also (x, y), but it is a direction and not a place. A "unit" arrow is exactly 1 cm long.
  - A HEADING (or compass) is an angle in radians: 0 = facing the goal we attack, + = turned left (anticlockwise).
    math.radians(90) turns degrees into radians. 180 degrees = pi = 3.14 radians."""
import math
import time

import numpy as np


# ======== 1. Angles

def wrap_pi(angle):
    """The same angle, written between -pi and pi (-180 and 180 degrees)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def angle_diff(a, b):
    """How far to turn to get from angle b to angle a, the short way round (-pi to pi, + = left)."""
    return math.atan2(math.sin(a - b), math.cos(a - b))


# ======== 2. Points and arrows on the field

def dist(a, b):
    """Distance in cm between the points a and b."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def unit(arrow):
    """The same direction, made 1 cm long. (0, 0) if the arrow has no length."""
    length = math.hypot(arrow[0], arrow[1])
    if length < 1e-9:
        return (0.0, 0.0)
    return (arrow[0] / length, arrow[1] / length)


def arrow_to(start, end):
    """The unit arrow that points from the point start to the point end."""
    return unit((end[0] - start[0], end[1] - start[1]))


def move(point, arrow, cm):
    """The point you reach by going cm along the arrow. A negative cm goes backwards."""
    return [point[0] + arrow[0] * cm, point[1] + arrow[1] * cm]


def dot(a, b):
    """How much two arrows point the same way: for unit arrows 1 = same way, 0 = at a right angle, -1 = opposite.
    With one unit arrow it is how far the other arrow reaches along it, in cm."""
    return a[0] * b[0] + a[1] * b[1]


def left_of(arrow):
    """The arrow turned 90 degrees to the left."""
    return (-arrow[1], arrow[0])


def heading_for(arrow):
    """The heading of a robot that faces along the arrow."""
    return math.atan2(-arrow[0], arrow[1])


def heading_to(start, end):
    """The heading of a robot at the point start that faces the point end."""
    return heading_for((end[0] - start[0], end[1] - start[1]))


def facing(heading):
    """The unit arrow that points straight ahead of a robot with this heading."""
    return (-math.sin(heading), math.cos(heading))


def dist_to_segment(point, a, b):
    """(cm, share): how far the point is from the straight line between a and b, and where on that line the nearest
    place is (0 = at a, 1 = at b, 0.5 = half way)."""
    line = (b[0] - a[0], b[1] - a[1])
    length_squared = line[0] ** 2 + line[1] ** 2
    if length_squared < 1e-9:
        share_along = 0.0
    else:
        along = (point[0] - a[0]) * line[0] + (point[1] - a[1]) * line[1]
        share_along = max(0.0, min(1.0, along / length_squared))
    nearest = move(a, line, share_along)
    return dist(point, nearest), share_along


def clamp(value, lowest, highest):
    """The value, but never below lowest or above highest."""
    return max(lowest, min(highest, value))


def share(value, start, end):
    """0 when value is at start, 1 when it is at end, and in between on the way there (never outside 0 to 1)."""
    return min(1.0, max(0.0, (start - value) / (start - end)))


# ======== 3. Rotating points

def rotate(point, angle):
    """The point (or arrow) turned by angle radians to the left round (0, 0)."""
    c, s = math.cos(angle), math.sin(angle)
    return [point[0] * c - point[1] * s, point[0] * s + point[1] * c]


def rotate_points(points, angle):
    """rotate() for a whole numpy table of points (one per row) at once."""
    if len(points) == 0:
        return points
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]], dtype=points.dtype)


# ======== 4. Small tools

def other_goal(colour):
    return "blue" if colour == "yellow" else "yellow"


class Hysteresis:
    """Stops a decision flickering: a new value only counts once it has stayed the same for hold_time seconds.
    instant_enter = a function that says True for values that count straight away."""

    def __init__(self, hold_time, instant_enter=None):
        self.hold_time = hold_time
        self.instant_enter = instant_enter
        self.reset()

    def reset(self):
        self.current = None             # the value in use
        self._pending = None            # a new value waiting for hold_time to pass
        self._pending_since = None

    def update(self, raw_value):
        now = time.monotonic()
        if self.current is None:                                            # the very first value
            self.current = raw_value
        elif raw_value == self.current:                                     # no change
            self._pending = None
        elif self.instant_enter and self.instant_enter(raw_value):          # a change that counts at once
            self.current = raw_value
            self._pending = None
        elif raw_value != self._pending:                                    # a new change: start waiting
            self._pending = raw_value
            self._pending_since = now
        elif now - self._pending_since >= self.hold_time:                   # waited long enough
            self.current = raw_value
            self._pending = None
        return self.current


class PointTracker:
    """Smooths a point that is measured again and again (the ball): the answer is the average of the last few points.
    A point far from that average is ignored until enough of them come in a row."""

    def __init__(self, history=6, tolerance=25.0, lost_time=0.3):
        self.history = history          # how many points are averaged
        self.tolerance = tolerance      # cm: a point further than this from the average is a jump
        self.lost_time = lost_time      # s without a point after which there is no answer any more
        self.reset()

    def reset(self):
        self.points = []
        self.jumps_in_row = 0
        self.last_seen = 0.0

    def update(self, point, now=None):
        """Adds a measured point (None = not seen this time) and returns the smoothed point, or None."""
        now = time.monotonic() if now is None else now
        if point is None:
            return self.value(now)
        self.last_seen = now
        if self.points and dist(point, self.mean()) > self.tolerance:
            self.jumps_in_row += 1
            if self.jumps_in_row > self.history // 2:
                self.points = [point]
                self.jumps_in_row = 0
            return self.value(now)
        self.jumps_in_row = 0
        self.points.append(point)
        if len(self.points) > self.history:
            self.points.pop(0)
        return self.value(now)

    def mean(self):
        n = len(self.points)
        return [sum(p[0] for p in self.points) / n, sum(p[1] for p in self.points) / n]

    def value(self, now=None):
        now = time.monotonic() if now is None else now
        if not self.points or now - self.last_seen > self.lost_time:
            self.points = []
            return None
        return self.mean()


class HeadingFilter:
    """Takes the raw compass angles and removes jumps faster than the robot can turn. After a jump it carries on from
    the last good heading: self.offset is what gets added to every raw angle to make that work."""
    MAX_SPIN = 20.0     # radians per second: the fastest the robot can turn
    MARGIN = 0.3        # radians a reading may be off on top of that

    def __init__(self):
        self.offset = 0.0
        self.last = None            # (time, heading) of the last reading
        self.jumps = 0              # how many jumps were removed so far
        self._reanchor = False

    def reanchor(self):
        """The next reading counts as the same heading as the last one (the compass was restarted)."""
        self._reanchor = True

    def continue_from(self, heading):
        """The next reading counts as this heading."""
        self.last = (-1e9, heading)
        self._reanchor = True

    def update(self, raw, t):
        """The filtered heading for the raw angle measured at time t."""
        heading = wrap_pi(raw + self.offset)
        if self.last is not None:
            last_t, last_heading = self.last
            if self._reanchor:
                self._reanchor = False
                self.offset = wrap_pi(self.offset + angle_diff(last_heading, heading))
                heading = last_heading
            else:
                turned = angle_diff(heading, last_heading)
                most_possible = self.MAX_SPIN * max(t - last_t, 0.0) + self.MARGIN
                if abs(turned) > most_possible:
                    self.offset = wrap_pi(self.offset - turned)
                    heading = last_heading
                    self.jumps += 1
        self.last = (t, heading)
        return heading
