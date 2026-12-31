"""The camera: turns every picture into the places of the ball, the goals, the lines and the other robots.

The camera looks up into a round mirror, so one picture shows everything round the robot. In the picture our robot is
in the middle, pixels near the middle are close to us and pixels at the edge are far away.

What happens to ONE picture (analyse_frame, about 100 times a second):

    camera picture
      |   find_colours()    which pixels are orange, yellow, blue, white, green?   -> one mask for each colour
      v
    masks
      |   detect()          find_field()    the green carpet: only things on it count
      |                     find_ball()     the biggest orange blob
      |                     find_goals()    the yellow and the blue blobs
      |                     find_lines()    white pixels that belong to lines
      |                     find_robots()   things on the carpet that have none of our colours
      v
    Detections              ball, goals, line points and robots, in cm from the robot: [to the right, ahead]

Contents:
  1. Settings
  2. The result: Detections
  3. One picture from start to end: analyse_frame and detect   <- start reading here
  4. Colours
  5. The field and the ball
  6. The goals and the lines
  7. The other robots
  8. Tools for blobs and masks
  9. RobotVision: which colour is what and how far away each pixel is (worked out once, when the program starts)
 10. VisionThread: takes pictures all the time and gives them to the workers

The settings of the camera, the colours and the distances come from robot_vision_config.json. test_camera.py makes it.

Words used here:
  mask      a black and white picture: 255 where something is and 0 everywhere else
  blob      a patch of pixels that touch each other
  contour   the outline of a blob: a list of its edge pixels
  px        pixel. (0, 0) is the top left corner of the picture, and y grows DOWN
  cm        from the middle of the robot: x = to the right, y = ahead
  rv        the RobotVision object: it knows the colours and the distances"""
import base64
import collections
import json
import math
import multiprocessing
import multiprocessing.connection
import threading
import time
from functools import cached_property

import cv2
import numpy as np

import field
import robot_config as cfg

# ======== 1. Settings (TUNE: areas in cm^2, distances in cm)

# ---- the ball
BALL_MIN_AREA = 2.0             # an orange blob must be at least this big ...
BALL_MIN_PX = 3                 # ... and have this many pixels
FAR_BALL_CM = 45.0              # the colour "orange_far" counts as orange only further away than this

# ---- a ball in front of the yellow goal (the shadows of the goal look orange too)
BALL_GOAL_HUE_GAP = 4           # a hue up to this many steps below yellow counts as "yellowish"
BALL_GOAL_GAP_PX = 1            # pixels this close to yellow are dropped in the second try
BALL_GOAL_MIN_W = 0.45          # the blob must be this many ball sizes wide ...
BALL_GOAL_MAX_W = 1.5           # ... and at most this many
BALL_GOAL_FILL = 0.5            # it must fill this part of the smallest box round it
BALL_GOAL_YELLOWISH = 0.7       # at most this part of it may be yellowish

# ---- the goals and the field
GOAL_MIN_AREA = 15.0            # smallest patch of a goal
GREEN_MIN_AREA = 30.0           # smallest patch of green ...
FIELD_MIN_AREA = 600.0          # ... and how much green it must see in all to know the field
HULL_MARGIN = 6.0               # the ball and the lines may be this far outside the green

# ---- the lines
LINE_MAX_POINTS = 250           # at most this many line points are handed on
LINE_MAX_RANGE = 120.0          # lines further away are not used

# ---- the other robots
OBSTACLE_MIN_AREA = 40.0        # smallest patch of a robot
OBSTACLE_MIN_SIZE = 12.0        # smallest robot
OBSTACLE_KERNEL = field.PENALTY_LINE_W + 2.0    # thinner things are no robots
OBSTACLE_BODY_MARGIN = 2.0      # this much round our own robot is left out
OBSTACLE_LINE_MARGIN = 3.0      # this close to a white line nothing counts as a robot ...
OBSTACLE_LINE_MARGIN_FAR = 6.0  # ... and this close when it is far away ...
OBSTACLE_FAR = 60.0             # ... which means further than this
OBSTACLE_MAX_RANGE = 82.0       # robots further away are not used
OBSTACLE_GRID_PPC = 2.0         # pixels per cm of the view from above in which robots are searched

# ---- two robots in one blob: cut them apart
OBSTACLE_SPLIT_BIN = math.radians(3.0)      # it measures the distance in steps of this angle ...
OBSTACLE_SPLIT_JUMP = 6.0       # ... and cuts where the distance jumps this much ...
OBSTACLE_SPLIT_RISE = 4.0       # ... or at a place this much further away than both sides ...
OBSTACLE_SPLIT_MIN_W = 6.0      # ... when both pieces are at least this wide

# ---- white robots
WHITE_BODY_KERNEL = 12.0        # white things thicker than this are robots, not lines
WHITE_BODY_MARGIN = OBSTACLE_LINE_MARGIN_FAR    # line points this close to a white robot are not used
WHITE_GRID_PPC = 1.0            # pixels per cm of the view from above in which white robots are searched

# ---- measuring how thick a blob is
THICKNESS_GRID_PPC = 2.0        # pixels per cm

assert LINE_MAX_RANGE + WHITE_BODY_KERNEL >= OBSTACLE_MAX_RANGE + 2 * cfg.ROBOT_RADIUS, \
    "the view for white robots must cover the view for robots"


# ======== 2. The result

Goal = collections.namedtuple("Goal", "near centre edges", defaults=(None,))
Obstacle = collections.namedtuple("Obstacle", "near size centre", defaults=(None,))


class Detections:
    """What the camera found in one picture. Places are [right, ahead] in cm from the robot.

      t, compass      when the picture was taken, and the compass then
      ball            the nearest point of the ball, or None
      goals           {"yellow": Goal or None, "blue": Goal or None}
                      Goal: near = nearest point, centre, edges = directions of its two ends (radians)
      line_pts        points on white lines: a table with one row [right, ahead] for each point
      obstacles       the other robots. Obstacle: near = nearest point, size, centre
      field_visible   True = it sees enough green
      hull_px         the outline of the green area in pixels, to draw it. None when it sees too little green"""

    def __init__(self, t, compass):
        self.t = t
        self.compass = compass
        self.ball = None
        self.goals = {"yellow": None, "blue": None}
        self.line_pts = np.zeros((0, 2), np.float32)
        self.obstacles = []
        self.field_visible = False
        self.hull_px = None


# ======== 3. One picture from start to end

def analyse_frame(rv, picture, t, compass):
    """Everything that happens to one picture. t = when it was taken, compass = the heading then.
    Gives (Detections, Result): the things that were found, and the masks."""
    result = rv.process(picture)                    # which pixels have which colour? (find_colours)
    return detect(rv, result, t, compass), result


def detect(rv, result, t, compass):
    """Finds the things in the masks and works out where they are."""
    found = Detections(t, compass)
    masks = result.masks

    # the green carpet. The ball and the lines only count on it, or a little beside it
    field_area, found.hull_px = find_field(rv, masks["green"])
    found.field_visible = field_area is not None
    near_field = grown_field(rv, found.hull_px) if found.field_visible else rv.valid

    # the ball
    orange = cv2.bitwise_and(masks["orange"], near_field)
    found.ball = find_ball(rv, orange, masks["yellow"], result.labels)

    # the goals
    found.goals["yellow"] = find_goal(rv, masks["yellow"])
    found.goals["blue"] = find_goal(rv, masks["blue"])

    # the lines. Thick white things are robots: they are found first and left out of the lines
    white = cv2.bitwise_and(cv2.bitwise_and(masks["white"], near_field), rv.line_range_mask)
    white_robots = find_white_robots(rv, white)
    found.line_pts = find_lines(rv, white, white_robots)

    # the other robots
    if found.field_visible and cfg.ENEMY_DETECTION:
        found.obstacles = find_robots(rv, result, field_area, orange, white_robots)
    return found


# ======== 4. Colours
#
# Every pixel gets a "label": one number in which each bit stands for one colour, so that a pixel can have several
# colours at once. With the bits below, 16 (binary 010000) = orange and 18 (010010) = orange and yellow.

COLOURS = ("blue", "yellow", "white", "green", "orange")
BITS = {"blue": 1, "yellow": 2, "white": 4, "green": 8, "orange": 16}
COLOUR_BITS = 31                # all five together
FAR_ORANGE_BIT = 32             # the colour "orange_far"
NEAR_YELLOW_BIT = 64            # "yellowish": the hue is just below yellow


class Result:
    """The colours of one picture.
      masks     {"orange": mask, "yellow": mask, ...}
      labels    the colour bits of every pixel
      centre    the pixel where our robot is
      frame     the colour picture itself (only made when somebody asks for it, to show it)"""

    __slots__ = ("masks", "centre", "labels", "_frame", "_make_frame")

    def __init__(self, masks, centre, labels, make_frame):
        self.masks, self.centre, self.labels = masks, centre, labels
        self._frame, self._make_frame = None, make_frame

    @property
    def frame(self):
        if self._frame is None:
            self._frame = self._make_frame()
        return self._frame


def find_colours(rv, picture):
    """A camera picture -> the masks of all colours."""
    # 1. the colours of every pixel, in the box round the mirror
    x, y, w, h = rv.warp.crop
    labels = label_pixels(rv, picture[y:y + h, x:x + w])
    labels = rv.warp.labels(labels)         # full size again, and turned the right way up

    # 2. far away the ball looks pale: there "orange_far" counts as orange too
    if rv.far_orange_area is not None:
        far_orange = cv2.bitwise_and(labels, rv.far_orange_area)
        far_orange = cv2.threshold(far_orange, 0, BITS["orange"], cv2.THRESH_BINARY)[1]
        labels = cv2.bitwise_or(cv2.bitwise_and(labels, rv.all_but_far_orange), far_orange)

    # 3. no colour on our own robot, outside the mirror and where the ignore mask is painted
    x1, y1, x2, y2 = rv.ignore_box
    labels[y1:y2, x1:x2] = 0
    if rv.seen is not None:
        labels = cv2.bitwise_and(labels, rv.seen)

    # 4. take away single wrong pixels. Far away the ball is only a few pixels big: there orange specks stay
    cleaned = remove_specks(labels, rv.morph_kernel)
    if rv.keep_specks is not None:
        cleaned = cv2.bitwise_or(cleaned, cv2.bitwise_and(labels, rv.keep_specks))

    # 5. one mask for each colour: 255 where its bit is set
    masks = {}
    for colour in COLOURS:
        has_colour = cv2.bitwise_and(cleaned, rv.bit_picture[colour])
        masks[colour] = cv2.threshold(has_colour, 0, 255, cv2.THRESH_BINARY)[1]
    return Result(masks, rv.centre, cleaned, lambda: rv.warp.colour(picture))


def label_pixels(rv, picture):
    """The colour bits of every pixel. A pixel is orange when its hue AND its saturation AND its value are in the range
    of orange. rv.colour_table says for each of the 256 possible hues (saturations, values) which colours it fits."""
    hue, saturation, value = cv2.split(cv2.cvtColor(picture, cv2.COLOR_BGR2HSV))
    fits_hue = cv2.LUT(hue, rv.colour_table[0])             # LUT: looks up every pixel in the table
    fits_saturation = cv2.LUT(saturation, rv.colour_table[1])
    fits_value = cv2.LUT(value, rv.colour_table[2])
    return cv2.bitwise_and(cv2.bitwise_and(fits_hue, fits_saturation), fits_value)


def remove_specks(labels, size):
    """Takes away specks smaller than size x size pixels, for all colours at once."""
    if size <= 1:
        return labels
    shrunk = combine_neighbours(labels, size, cv2.bitwise_and)  # a pixel keeps a colour if all pixels round it have it
    return combine_neighbours(shrunk, size, cv2.bitwise_or)     # what is left grows back to its old size


def combine_neighbours(labels, size, combine):
    """Combines every pixel with the pixels round it (size x size): first with those left and right of it, then with
    those above and below. It does that by laying the picture over itself, moved by a few pixels."""
    before = size // 2
    offsets = [offset for offset in range(-before, size - before) if offset != 0]
    height, width = labels.shape

    out = labels.copy()
    for offset in offsets:
        here, there = overlap(width, offset)
        combine(out[:, here], labels[:, there], dst=out[:, here])
    labels = out

    out = labels.copy()
    for offset in offsets:
        here, there = overlap(height, offset)
        combine(out[here], labels[there], dst=out[here])
    return out


def overlap(length, offset):
    """Which rows (or columns) of a picture lie on each other when a copy of it is moved by offset."""
    if offset > 0:
        return slice(0, length - offset), slice(offset, length)
    return slice(-offset, length), slice(0, length + offset)


# ======== 5. The field and the ball

def find_field(rv, green):
    """The carpet: the green patches with everything between them. Gives (mask, outline), or (None, None) when it sees
    too little green."""
    patches = big_contours(green, rv.px_area(GREEN_MIN_AREA), cv2.CHAIN_APPROX_SIMPLE)
    if not patches or sum(cv2.contourArea(patch) for patch in patches) < rv.px_area(FIELD_MIN_AREA):
        return None, None
    outline = cv2.convexHull(np.vstack(patches))        # like a rubber band round all patches
    area = np.zeros_like(green)
    cv2.fillConvexPoly(area, outline, 255)
    return cv2.bitwise_and(area, rv.valid), outline


def grown_field(rv, outline):
    """The mask of the field, HULL_MARGIN bigger on every side."""
    area = np.zeros_like(rv.valid)
    cv2.fillConvexPoly(area, outline, 255)
    thickness = max(1, int(round(2 * HULL_MARGIN * rv.px_per_cm)))
    cv2.polylines(area, [outline], True, 255, thickness)        # a thick line on the outline: half of it is outside
    return cv2.bitwise_and(area, rv.valid)


# a blob of orange: pixels = small picture of it (True/False), box = where that small picture is (rows, columns) in the
# part of the picture that has orange in it, area = number of pixels
Blob = collections.namedtuple("Blob", "pixels box area")


def find_ball(rv, orange, yellow, labels):
    """The nearest point of the ball, or None. The ball is the biggest orange blob that does not touch the yellow goal.
    Without such a blob: the one in the goal that looks most like a ball."""
    x, y, w, h = cv2.boundingRect(orange)       # only work on the part that has orange in it
    if w == 0:
        return None
    part = (slice(y, y + h), slice(x, x + w))
    blobs = orange_blobs(orange[part], max(BALL_MIN_PX, rv.px_area(BALL_MIN_AREA)))
    if not blobs:
        return None

    goal = goal_area(rv, yellow)
    if goal is None:
        free_blobs = blobs
    else:
        free_blobs = [blob for blob in blobs if not goal[part][blob.box][blob.pixels].any()]
    if free_blobs:
        ball = max(free_blobs, key=lambda blob: blob.area)
    else:
        yellowish = (labels[part] & NEAR_YELLOW_BIT) > 0
        near_yellow = cv2.dilate(yellow, square(2 * BALL_GOAL_GAP_PX + 1))[part] > 0
        ball = best_blob_in_goal(rv, blobs, yellowish, near_yellow, (x, y))
        if ball is None:
            return None
    return nearest_place(*blob_cm(rv, ball, (x, y)))


def orange_blobs(orange, min_pixels):
    """All blobs in the mask with at least this many pixels."""
    how_many, numbers, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    blobs = []
    for i in range(1, how_many):            # 0 is the background. numbers = the number of the blob of every pixel
        left, top, width, height, area = stats[i]
        if area >= min_pixels:
            box = (slice(top, top + height), slice(left, left + width))
            blobs.append(Blob(numbers[box] == i, box, area))
    return blobs


def goal_area(rv, yellow):
    """The area of the yellow goal as a mask, or None when there is none."""
    patches = big_contours(yellow, rv.px_area(GOAL_MIN_AREA), cv2.CHAIN_APPROX_SIMPLE)
    if not patches:
        return None
    area = np.zeros_like(yellow)
    for patch in patches:
        cv2.fillConvexPoly(area, cv2.convexHull(patch), 255)
    return cv2.dilate(area, square(2 * BALL_GOAL_GAP_PX + 1)) > 0


def best_blob_in_goal(rv, blobs, yellowish, near_yellow, corner):
    """All orange blobs touch the yellow goal: which of them looks most like the ball? Each blob is tried as it is, and if
    that does not look like a ball without its yellowish pixels and those next to yellow."""
    best, best_score = None, None
    for blob in blobs:
        without_yellow = blob.pixels & ~(near_yellow | yellowish)[blob.box]
        for pixels in (blob.pixels, without_yellow):
            candidate = Blob(pixels, blob.box, np.count_nonzero(pixels))
            score = ball_score(rv, candidate, yellowish[blob.box], corner)
            if score is not None:
                if best is None or score > best_score:
                    best, best_score = candidate, score
                break
    return best


def ball_score(rv, blob, yellowish, corner):
    """How much a blob in the goal looks like the ball: 0 = perfect, lower = worse, None = it can't be the ball."""
    if blob.area < max(BALL_MIN_PX, rv.px_area(BALL_MIN_AREA)):
        return None

    # not mostly yellowish
    yellowish_part = np.count_nonzero(yellowish[blob.pixels]) / blob.area
    if yellowish_part > BALL_GOAL_YELLOWISH:
        return None

    # solid: it fills the smallest box round it
    rows, columns = np.nonzero(blob.pixels)
    box_w, box_h = cv2.minAreaRect(np.stack([columns, rows], axis=1).astype(np.float32))[1]
    if blob.area < BALL_GOAL_FILL * (box_w + 1) * (box_h + 1):
        return None

    # about as wide as a ball
    x, y = blob_cm(rv, blob, corner)
    width = width_seen(x, y) / (2 * cfg.BALL_RADIUS)
    if not BALL_GOAL_MIN_W <= width <= BALL_GOAL_MAX_W:
        return None
    return -yellowish_part - abs(width - 1.0)


def blob_cm(rv, blob, corner):
    """The places of all pixels of a blob in cm: (x of each pixel, y of each pixel). corner = the pixel where the part of
    the picture begins that the blob's box is measured in."""
    rows, columns = np.nonzero(blob.pixels)
    return rv.to_cm(columns.astype(np.float32) + corner[0] + blob.box[1].start,
                    rows.astype(np.float32) + corner[1] + blob.box[0].start)


# ======== 6. The goals and the lines

def find_goal(rv, mask):
    """The goal of one colour (mask = the pixels of that colour), or None."""
    patches = big_contours(mask, rv.px_area(GOAL_MIN_AREA))
    if not patches:
        return None
    x, y = contour_cm(rv, np.vstack(patches))           # the edge pixels of all patches together
    near = nearest_place(x, y)
    centre = [float(x.min() + x.max()) / 2.0, float(y.min() + y.max()) / 2.0]
    return Goal(near, centre, end_directions(x, y, near))


def find_lines(rv, white, white_robots):
    """Points on the white lines: at most LINE_MAX_POINTS, not too far away and not on white robots."""
    pixels = all_pixels(white)
    if pixels is None:
        return np.zeros((0, 2), np.float32)
    x, y = rv.to_cm(pixels[:, 0], pixels[:, 1])
    keep = x * x + y * y < LINE_MAX_RANGE ** 2
    if white_robots is not None:
        keep &= ~is_on_mask(rv.white_view, white_robots.grown, x, y)
    x, y = x[keep], y[keep]
    if len(x) > LINE_MAX_POINTS:            # too many: take some, evenly spread
        chosen = np.linspace(0, len(x) - 1, LINE_MAX_POINTS).astype(np.int32)
        x, y = x[chosen], y[chosen]
    return np.stack([x, y], axis=1).astype(np.float32)


# ======== 7. The other robots
#
# There is no colour for "robot". A robot is what is left over: it stands on the carpet, has none of our colours and is
# thicker than a line. In the mirror picture a robot far away looks smaller than a near one, so the search is done in a
# "view from above" in which 1 cm has the same number of pixels everywhere (TopDownGrid).

WhiteRobots = collections.namedtuple("WhiteRobots", "bodies grown")     # two masks: the robots, and a bit more round them


def find_robots(rv, result, field_area, orange, white_robots):
    """All other robots: [Obstacle, ...]."""
    view = rv.robot_view

    # 1. everything on the carpet that has no colour, but not next to white lines (their edges look grey)
    uncoloured = uncoloured_pixels(rv, result.labels, field_area)
    not_near_lines = cv2.bitwise_not(near_white(rv, result.masks["white"]))
    unknown = to_view(rv, view, cv2.bitwise_and(uncoloured, not_near_lines))

    # 2. add the white robots, and what has no colour close to them
    if white_robots is not None:
        bodies, grown = white_robots_in_view(rv, white_robots, unknown.shape)
        unknown = cv2.bitwise_or(unknown, bodies)
        unknown = cv2.bitwise_or(unknown, cv2.bitwise_and(grown, to_view(rv, view, uncoloured)))

    # 3. take away what is too thin
    unknown = cv2.morphologyEx(unknown, cv2.MORPH_OPEN, square(view_px(view, OBSTACLE_KERNEL)))

    # 4. every thick blob is a robot, or several robots next to each other
    ball = all_pixels(orange)
    ball = None if ball is None else rv.to_cm(ball[:, 0], ball[:, 1])
    robots = []
    for blob in big_contours(unknown, view.px_area(OBSTACLE_MIN_AREA)):
        if thickness_cm(view, blob) >= OBSTACLE_KERNEL:
            robots += robots_in_blob(view, blob, ball)
    robots = [robot for robot in robots if robot.near[0] ** 2 + robot.near[1] ** 2 < OBSTACLE_MAX_RANGE ** 2]
    return tidy_robots(robots)


def uncoloured_pixels(rv, labels, field_area):
    """The mask of the pixels on the carpet that have none of our colours, without our own robot."""
    no_colour = cv2.threshold(labels & COLOUR_BITS, 0, 255, cv2.THRESH_BINARY_INV)[1]
    mask = cv2.bitwise_and(field_area, no_colour)
    x1, y1, x2, y2 = rv.ignore_box
    margin = int(round(OBSTACLE_BODY_MARGIN * rv.px_per_cm))
    mask[max(y1 - margin, 0):y2 + margin, max(x1 - margin, 0):x2 + margin] = 0
    own_radius = int(round(rv.radius_px(cfg.ROBOT_RADIUS + OBSTACLE_BODY_MARGIN)))
    cv2.circle(mask, rv.centre_px(), own_radius, 0, -1)
    return mask


def near_white(rv, white):
    """The mask of everything close to a white pixel. Far away "close" means a bit more."""
    close = cv2.dilate(white, square(grow_px(rv, OBSTACLE_LINE_MARGIN)))
    close_far_away = cv2.dilate(white, square(grow_px(rv, OBSTACLE_LINE_MARGIN_FAR)))
    return cv2.bitwise_or(close, cv2.bitwise_and(close_far_away, rv.far_away_mask))


def find_white_robots(rv, white):
    """White patches that are too thick to be a line, seen from above. None when there are none."""
    if WHITE_BODY_KERNEL <= 0 or cv2.countNonZero(white) == 0:
        return None
    view = rv.white_view
    bodies = cv2.morphologyEx(to_view(rv, view, white), cv2.MORPH_OPEN, square(view_px(view, WHITE_BODY_KERNEL)))
    if cv2.countNonZero(bodies) == 0:
        return None
    return WhiteRobots(bodies, cv2.dilate(bodies, square(grow_px(view, WHITE_BODY_MARGIN))))


def white_robots_in_view(rv, white_robots, shape):
    """The two masks of the white robots, changed from the white view to the size (shape) of the robot view."""
    if rv.white_view is rv.robot_view:
        return white_robots
    scale = rv.robot_view.px_per_cm / rv.white_view.px_per_cm
    cut_off = (int(round(2 * rv.white_view.half * scale)) - shape[0]) // 2

    def resized(mask):
        big = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        return big[cut_off:cut_off + shape[0], cut_off:cut_off + shape[1]]
    return resized(white_robots.bodies), resized(white_robots.grown)


def robots_in_blob(view, blob, ball):
    """The robots in one blob: [Obstacle, ...]. Mostly one. Two robots next to each other look like one wide blob: then
    the distance to it jumps somewhere on the way from its right end to its left end, and there it is cut.
    ball = the places of the orange pixels (x, y): the ball can hide a part of a robot."""
    x, y = contour_cm(view, blob)
    distance = np.hypot(x, y)
    nearest = int(np.argmin(distance))
    near = [float(x[nearest]), float(y[nearest])]

    # the direction to every edge point, from the nearest point. Then sort them into slices of 3 degrees
    to_near = math.atan2(y[nearest], x[nearest])
    direction = wrap_angles(np.arctan2(y, x) - to_near)
    right_end = float(direction.min())
    slice_of = ((direction - right_end) / OBSTACLE_SPLIT_BIN).astype(np.int32)
    slices = int(slice_of.max()) + 1

    cuts = []
    if slices >= 3:
        profile = nearest_in_slices(slice_of, distance, slices)
        if ball is not None:
            ball_direction = wrap_angles(np.arctan2(ball[1], ball[0]) - to_near)
            ball_slice = np.floor((ball_direction - right_end) / OBSTACLE_SPLIT_BIN).astype(np.int32)
            inside = (ball_slice >= 0) & (ball_slice < slices)
            ball_profile = nearest_in_slices(ball_slice[inside], np.hypot(ball[0], ball[1])[inside], slices)
            profile[ball_profile < profile] = np.nan        # the ball is in front: the distance is not known
        profile[np.isinf(profile)] = np.nan
        cuts = where_to_cut(profile, float(distance[nearest]))
    if not cuts:
        return [Obstacle(near, size_cm(view, blob), robot_centre(x, y, near))]

    robots = []
    ends = [0] + cuts + [slices]
    for first, last in zip(ends, ends[1:]):
        in_piece = (slice_of >= first) & (slice_of < last)
        if not in_piece.any():
            continue
        k = int(np.argmin(np.where(in_piece, distance, np.inf)))        # the nearest point of this piece
        right, left = float(direction[in_piece].min()), float(direction[in_piece].max())
        middle = to_near + (right + left) / 2
        to_centre = float(distance[k]) + cfg.ROBOT_RADIUS
        centre = [to_centre * math.cos(middle), to_centre * math.sin(middle)]
        robots.append(Obstacle([float(x[k]), float(y[k])], (left - right) * to_centre, centre))
    return robots


def nearest_in_slices(slice_of, distance, slices):
    """The smallest distance in every slice (infinite when the slice has no point)."""
    nearest = np.full(slices, np.inf)
    np.minimum.at(nearest, slice_of, distance)
    return nearest


def where_to_cut(profile, nearest):
    """The slices at which a blob is cut in two. profile = the distance in every slice (nan = not known): a robot is a
    dip in it. nearest = the smallest distance of the whole blob."""
    known = np.nonzero(~np.isnan(profile))[0]
    if len(known) < 3:
        return []
    p = profile[known]

    # where the distance jumps
    cuts = [int(known[i]) for i in range(1, len(p)) if abs(p[i] - p[i - 1]) > OBSTACLE_SPLIT_JUMP]

    # at the highest place between two dips
    dips = [i for i in range(len(p)) if (i == 0 or p[i] <= p[i - 1]) and (i == len(p) - 1 or p[i] < p[i + 1])]
    for a, b in zip(dips, dips[1:]):
        top = a + int(np.argmax(p[a:b + 1]))
        already_cut = any(known[a] < cut <= known[b] for cut in cuts)
        if p[top] - max(p[a], p[b]) >= OBSTACLE_SPLIT_RISE and not already_cut:
            cuts.append(int(known[top]))
    cuts = sorted(set(cuts))

    # only cuts that leave a wide enough piece on both sides
    min_slices = OBSTACLE_SPLIT_MIN_W / max(nearest * OBSTACLE_SPLIT_BIN, 1e-6)
    kept, last = [], int(known[0])
    for i, cut in enumerate(cuts):
        following = cuts[i + 1] if i + 1 < len(cuts) else int(known[-1]) + 1
        if cut - last >= min_slices and following - cut >= min_slices:
            kept.append(cut)
            last = cut
    return kept


def robot_centre(x, y, near):
    """The middle of a robot: ROBOT_RADIUS behind its nearest point, in the direction of the middle of its width."""
    left, right = end_directions(x, y, near)
    middle = (left + right) / 2
    distance = math.hypot(near[0], near[1]) + cfg.ROBOT_RADIUS
    return [distance * math.cos(middle), distance * math.sin(middle)]


def tidy_robots(found):
    """Puts pieces of the same robot together, and drops small ones and ones behind another robot."""
    robots = []
    for new in sorted(found, key=lambda robot: robot.near[0] ** 2 + robot.near[1] ** 2):        # nearest first
        same = next((i for i, robot in enumerate(robots) if math.dist(robot.centre, new.centre) < cfg.ROBOT_RADIUS), None)
        if same is not None:
            robots[same] = robots[same]._replace(size=math.hypot(robots[same].size, new.size))
        elif new.size >= OBSTACLE_MIN_SIZE and not any(is_hidden_behind(new, robot) for robot in robots):
            robots.append(new)
    return robots


def is_hidden_behind(far, near):
    """True when the far robot stands completely behind the near one."""
    far_distance, near_distance = math.hypot(*far.centre), math.hypot(*near.centre)
    if far_distance <= near_distance:
        return False
    far_half_width = math.asin(min(1.0, far.size / 2 / far_distance))           # as angles, seen from us
    near_half_width = math.asin(min(1.0, cfg.ROBOT_RADIUS / near_distance))
    between = abs(wrap_angles(math.atan2(far.centre[1], far.centre[0]) - math.atan2(near.centre[1], near.centre[0])))
    return between + far_half_width < near_half_width


class TopDownGrid:
    """A view from above with the same number of pixels per cm everywhere, made out of the mirror picture. The robot is
    in the middle of it."""

    def __init__(self, rv, px_per_cm, reach_cm):
        self.px_per_cm = px_per_cm
        self.half = int(math.ceil(reach_cm * px_per_cm))        # pixels from the middle to the edge
        size = 2 * self.half
        # for every pixel of this view: which pixel of the camera picture goes there?
        columns, rows = np.meshgrid(np.arange(size, dtype=np.float64) + 0.5, np.arange(size, dtype=np.float64) + 0.5)
        from_x, from_y = rv.to_px((columns - self.half) / px_per_cm, (self.half - rows) / px_per_cm)
        self.maps = cv2.convertMaps(from_x.astype(np.float32), from_y.astype(np.float32), cv2.CV_16SC2)

    def to_cm(self, px, py):
        return (px + 0.5 - self.half) / self.px_per_cm, (self.half - py - 0.5) / self.px_per_cm

    def to_px(self, x_cm, y_cm):
        return x_cm * self.px_per_cm + self.half - 0.5, self.half - y_cm * self.px_per_cm - 0.5

    def px_area(self, cm2):
        return cm2 * self.px_per_cm ** 2

    def remap(self, mask):
        """A mask of the camera picture, seen from above."""
        return cv2.remap(mask, *self.maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def to_view(rv, view, mask):
    """A mask of the camera picture, changed to the view. (Without a mirror the view is the camera picture itself.)"""
    return mask if view is rv else view.remap(mask)


# ======== 8. Tools for blobs and masks. "view" = the camera picture (rv) or a TopDownGrid

def big_contours(mask, min_area, approx=cv2.CHAIN_APPROX_NONE):
    """The outlines of all blobs with at least this area (in pixels)."""
    x, y, w, h = cv2.boundingRect(mask)     # only search in the part that is not empty
    if w == 0:
        return []
    contours, _ = cv2.findContours(mask[y:y + h, x:x + w], cv2.RETR_EXTERNAL, approx, offset=(x, y))
    return [contour for contour in contours if cv2.contourArea(contour) >= min_area]


def all_pixels(mask):
    """All pixels of a mask: a table with one row [px, py] for each. None when the mask is empty."""
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0:
        return None
    pixels = cv2.findNonZero(mask[y:y + h, x:x + w]) + np.array((x, y), np.int32)
    return pixels.reshape(-1, 2).astype(np.float32)


def contour_cm(view, contour):
    """The points of a contour in cm: (x of each point, y of each point)."""
    points = contour.reshape(-1, 2).astype(np.float32)
    return view.to_cm(points[:, 0], points[:, 1])


def nearest_place(x, y):
    """The one of these places (cm) that is nearest to the robot: [x, y]."""
    i = int(np.argmin(x * x + y * y))
    return [float(x[i]), float(y[i])]


def end_directions(x, y, near):
    """The directions of the two ends of a thing, seen from the robot (radians, the smaller one first)."""
    to_near = math.atan2(near[1], near[0])
    direction = wrap_angles(np.arctan2(y, x) - to_near)
    return to_near + float(direction.min()), to_near + float(direction.max())


def width_seen(x, y):
    """How wide a thing looks from the robot (cm)."""
    to_middle = math.atan2(float(y.mean()), float(x.mean()))
    direction = wrap_angles(np.arctan2(y, x) - to_middle)
    return float(direction.max() - direction.min()) * float(np.hypot(x, y).mean())


def size_cm(view, contour):
    """How big a blob is: the side of a square with the same area."""
    x, y = contour_cm(view, contour)
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    return math.sqrt(area)


def thickness_cm(view, contour):
    """How thick a blob is at its thickest place. It draws the blob and measures how far its inside is from its edge."""
    x, y = contour_cm(view, contour)
    px = (x - x.min()) * THICKNESS_GRID_PPC + 2
    py = (y - y.min()) * THICKNESS_GRID_PPC + 2
    drawing = np.zeros((int(py.max()) + 4, int(px.max()) + 4), np.uint8)
    cv2.fillPoly(drawing, [np.stack([px, py], axis=1).round().astype(np.int32)], 255)
    furthest_inside = cv2.distanceTransform(drawing, cv2.DIST_L2, 3).max()
    return 2.0 * float(furthest_inside) / THICKNESS_GRID_PPC


def is_on_mask(view, mask, x, y):
    """For every place (cm): True when it lies on the mask."""
    px, py = view.to_px(x, y)
    columns, rows = np.round(px).astype(np.int32), np.round(py).astype(np.int32)
    height, width = mask.shape[:2]
    inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    on_mask = np.zeros(len(x), bool)
    on_mask[inside] = mask[rows[inside], columns[inside]] > 0
    return on_mask


def wrap_angles(angles):
    """Angles brought into the range -180 to 180 degrees (in radians)."""
    return (angles + math.pi) % (2 * math.pi) - math.pi


def square(size_px):
    """A square of ones: the shape with which OpenCV grows (dilate) and shrinks (erode) a mask."""
    return np.ones((size_px, size_px), np.uint8)


def view_px(view, cm):
    """cm as a whole number of pixels, at least 1."""
    return max(1, int(round(cm * view.px_per_cm)))


def grow_px(view, cm):
    """The size of the square that grows a mask by this many cm on every side."""
    return view_px(view, 2 * cm) | 1        # "| 1" makes the number odd


# ======== 9. RobotVision: colours and distances. Everything here is worked out once, when the program starts

FALLBACK_PX_PER_CM = 1.0        # without a calibration
RADIAL_REF_CM = 80.0            # px_per_cm is worked out this far from the robot
RADIAL_KEEP_BALL_PX = 2.0       # orange specks stay from where the ball is smaller than this many speck sizes ...
RADIAL_FLAT_CENTRE_CM = 10.0    # ... but never closer than this
ROTATIONS = {"90_CLOCKWISE": cv2.ROTATE_90_CLOCKWISE, "180": cv2.ROTATE_180,
             "90_COUNTERCLOCKWISE": cv2.ROTATE_90_COUNTERCLOCKWISE, "NONE": None}


class RobotVision:
    """One calibrated camera: which colours count as what, and how many cm away each pixel is.

    mode says how the distances are worked out:
      "radial"      with the mirror: a table says how many cm a pixel is away, by its distance from the middle
      "topdown"     without a mirror: the picture is bent to look as if it was taken from above
      "undistort", "raw"    not calibrated: the distances are wrong"""

    def __init__(self, path="robot_vision_config.json"):
        with open(path) as f:
            config = json.load(f)
        if config.get("version") != 1:
            raise ValueError(f"unsupported config version {config.get('version')!r}")
        self.config = config
        self.size = tuple(config["capture_size"])
        self.rotation = ROTATIONS[config["rotation"]]
        self.morph_kernel = int(config["detection"]["morph_kernel"])
        self.colour_table = make_colour_table(config["hsv"])

        # distances
        seen = camera_seen_mask(config["detection"], self.size)
        width, height = self._setup_distances(config, seen)
        self.centre = self._robot_centre(config["robot_centre"], width, height)

        # which pixels are used
        self.ignore_box = self._ignore_box(config["detection"])
        self.seen = None if seen is None else self.warp.mask(seen)
        self.valid = self._valid_mask()

        # pictures full of colour bits that find_colours needs
        self.keep_specks = self._keep_specks_mask()
        self.far_orange_area = None
        if "orange_far" in config["hsv"]:
            self.far_orange_area = self._outside_circle(FAR_BALL_CM, FAR_ORANGE_BIT)
        self.all_but_far_orange = np.full(self.valid.shape, COLOUR_BITS | NEAR_YELLOW_BIT, np.uint8)
        self.bit_picture = {colour: np.full(self.valid.shape, BITS[colour], np.uint8) for colour in COLOURS}

    def process(self, picture):
        """The first step for every picture: its colours."""
        return find_colours(self, picture)

    # ---- pixels <-> cm

    def to_cm(self, px, py):
        """From pixels to cm from the robot: (right, ahead). Works for one pixel and for a whole list of them."""
        right, up = px - self.centre[0], self.centre[1] - py        # pixels from the robot's middle
        if self.mirror_table is None:
            return right / self.px_per_cm, up / self.px_per_cm
        table_px, table_cm = self.mirror_table
        pixels = np.hypot(right, up)
        cm = np.interp(pixels, table_px, table_cm)                  # look up the distance. The direction stays the same
        cm_per_px = cm / np.maximum(pixels, 1e-6)
        return right * cm_per_px, up * cm_per_px

    def to_px(self, x_cm, y_cm):
        """From cm to pixels."""
        if self.mirror_table is None:
            return self.centre[0] + x_cm * self.px_per_cm, self.centre[1] - y_cm * self.px_per_cm
        table_px, table_cm = self.mirror_table
        cm = np.hypot(x_cm, y_cm)
        px_per_cm = np.interp(cm, table_cm, table_px) / np.maximum(cm, 1e-6)
        return self.centre[0] + x_cm * px_per_cm, self.centre[1] - y_cm * px_per_cm

    def radius_px(self, cm):
        """How many pixels from the robot's middle a distance in cm is."""
        if self.mirror_table is None:
            return cm * self.px_per_cm
        table_px, table_cm = self.mirror_table
        return float(np.interp(cm, table_cm, table_px))

    def px_area(self, cm2):
        """An area in cm^2 as a number of pixels."""
        return cm2 * self.px_per_cm ** 2

    def centre_px(self):
        """The pixel where the robot's middle is, as whole numbers."""
        return tuple(int(round(v)) for v in self.centre)

    # ---- masks and views that are made when they are first used, and then kept

    @cached_property
    def line_range_mask(self):
        """255 closer than LINE_MAX_RANGE."""
        mask = np.zeros(self.valid.shape, np.uint8)
        cv2.circle(mask, self.centre_px(), int(math.ceil(self.radius_px(LINE_MAX_RANGE))) + 3, 255, -1)
        return mask

    @cached_property
    def far_away_mask(self):
        """255 further away than OBSTACLE_FAR."""
        return self._outside_circle(OBSTACLE_FAR, 255)

    @cached_property
    def robot_view(self):
        """The view from above in which robots are searched. Without a mirror: the picture itself."""
        if self.mode != "radial":
            return self
        return TopDownGrid(self, OBSTACLE_GRID_PPC, OBSTACLE_MAX_RANGE + 2 * cfg.ROBOT_RADIUS)

    @cached_property
    def white_view(self):
        """The view from above in which white robots are searched."""
        if self.mode != "radial":
            return self
        return TopDownGrid(self, WHITE_GRID_PPC, LINE_MAX_RANGE + WHITE_BODY_KERNEL)

    # ---- setting up

    def _setup_distances(self, config, seen):
        """Picks the way to work out distances from what the config file has. Gives the size of the picture."""
        lens, topdown, radial = config.get("lens"), config.get("topdown"), config.get("radial")
        self.mode = "raw"
        self.px_per_cm = FALLBACK_PX_PER_CM
        self.mirror_table = None
        if radial:
            self.mode = "radial"
            self.mirror_table = read_mirror_table(radial)
            self.px_per_cm = self._mirror_px_per_cm()
        elif topdown and (lens or topdown.get("model")):
            self.mode = "topdown"
            map_x, map_y, self.px_per_cm = topdown_maps(config)
        elif lens:
            self.mode = "undistort"
            map_x, map_y = undistort_maps(config, self.size)
        if self.mode in ("radial", "raw"):
            self.warp = TurnOnly(self.size, self.rotation, seen)
            return self.size
        black = label_pixels(self, np.zeros((1, 1, 3), np.uint8))[0, 0]
        self.warp = Bend(map_x, map_y, self.size, self.rotation, int(black))
        return map_x.shape[1], map_x.shape[0]

    def _mirror_px_per_cm(self):
        """Pixels per cm at RADIAL_REF_CM from the robot, for areas and sizes in the mirror picture."""
        table_px, table_cm = self.mirror_table
        cm = min(RADIAL_REF_CM, float(table_cm[-1]))
        px = float(np.interp(cm, table_cm, table_px))
        outwards = (px - float(np.interp(cm - 5.0, table_cm, table_px))) / 5.0
        sideways = px / max(cm, 1e-6)
        return max(0.2, min(outwards, sideways))

    def _robot_centre(self, configured, width, height):
        """The pixel where the robot's middle is, after the picture was turned."""
        if configured is None:
            turned_sideways = self.rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return (height / 2.0, width / 2.0) if turned_sideways else (width / 2.0, height / 2.0)
        x = min(max(configured[0], 0), width - 1)
        y = min(max(configured[1], 0), height - 1)
        if self.rotation == cv2.ROTATE_90_CLOCKWISE:
            return (height - 1 - y, x)
        if self.rotation == cv2.ROTATE_180:
            return (width - 1 - x, height - 1 - y)
        if self.rotation == cv2.ROTATE_90_COUNTERCLOCKWISE:
            return (y, width - 1 - x)
        return (x, y)

    def _ignore_box(self, detection):
        """The box round our own robot in which nothing is searched: (left, top, right, bottom) in pixels."""
        cm = detection.get("ignore_cm")
        if cm and any(cm.values()):
            left, top = self.to_px(-cm["left"], cm["front"])
            right, bottom = self.to_px(cm["right"], -cm["back"])
            box = (min(left, right), min(top, bottom), max(left, right), max(top, bottom))
        else:
            box = detection.get("ignore_box") or (0, 0, 0, 0)
        return tuple(max(int(round(v)), 0) for v in box)

    def _valid_mask(self):
        """255 for the pixels that can be used: inside the picture, seen by the camera and in the distance table."""
        valid = self.warp.valid
        if self.seen is not None:
            valid = cv2.bitwise_and(valid, self.seen)
        if self.mirror_table is not None:
            in_table = np.zeros_like(valid)
            cv2.circle(in_table, self.centre_px(), int(self.mirror_table[0][-1]), 255, -1)
            valid = cv2.bitwise_and(valid, in_table)
        return cv2.erode(valid, square(5))

    def _outside_circle(self, cm, value):
        """A picture with this value further away than cm, and 0 closer."""
        picture = np.full(self.valid.shape, value, np.uint8)
        cv2.circle(picture, self.centre_px(), int(round(self.radius_px(cm))), 0, -1)
        return picture

    def _keep_specks_mask(self):
        """The orange (and yellowish) bits far away, where the ball is so small that remove_specks would take it away.
        None when that is nowhere."""
        if self.mirror_table is None or self.morph_kernel <= 1:
            return None
        table_px, table_cm = self.mirror_table
        ball_px = np.gradient(table_px, table_cm, edge_order=1) * 2 * cfg.BALL_RADIUS       # its size at each distance
        too_small = np.nonzero(ball_px < RADIAL_KEEP_BALL_PX * self.morph_kernel)[0]
        too_small = too_small[table_cm[too_small] > RADIAL_FLAT_CENTRE_CM]
        if not len(too_small):
            return None
        far = np.full(self.valid.shape, 255, np.uint8)
        cv2.circle(far, self.centre_px(), int(table_px[too_small[0]]), 0, -1)
        return cv2.bitwise_and(far, BITS["orange"] | NEAR_YELLOW_BIT)

    def apply_camera(self, cam):
        """Sends the camera settings (exposure, gains, ...) to the camera."""
        controls = dict(self.config["camera"]["controls"])
        if "ColourGains" in controls:
            controls["ColourGains"] = tuple(controls["ColourGains"])
        supported = getattr(cam, "camera_controls", None)
        if isinstance(supported, dict) and supported:
            controls = {k: v for k, v in controls.items() if k in supported}
        cam.set_controls(controls)


def make_colour_table(ranges):
    """The table for label_pixels, from the colour ranges in the config file (lo and hi = lowest and highest hue,
    saturation and value). table[0][15] = the bits of all colours for which a hue of 15 is right. table[1] is the same
    for the saturation, table[2] for the value."""
    table = np.zeros((3, 256), np.uint8)
    bits = {**BITS, "orange_far": FAR_ORANGE_BIT}
    for colour, bit in bits.items():
        if colour in ranges:
            for channel in range(3):
                lowest, highest = int(ranges[colour]["lo"][channel]), int(ranges[colour]["hi"][channel])
                table[channel, lowest:highest + 1] |= bit
    lowest_yellow = int(ranges["yellow"]["lo"][0])
    table[0, max(lowest_yellow - BALL_GOAL_HUE_GAP, 0):lowest_yellow] |= NEAR_YELLOW_BIT
    table[1:] |= NEAR_YELLOW_BIT        # any saturation and any value
    return table


def read_mirror_table(radial):
    """The distance table of the mirror from the config file: (pixels from the middle, cm from the robot), two lists of
    the same length."""
    if radial.get("table_px"):
        pixels = np.array(radial["table_px"], np.float64)
        cm = np.array(radial["table_cm"], np.float64)
    else:
        pixels = np.linspace(0.0, float(radial["r_max_px"]), 512)
        cm = np.polyval(np.array(radial["coeffs"], np.float64), pixels)
    cm = np.maximum.accumulate(np.maximum(cm, 0.0))     # it must never get smaller towards the edge
    return pixels, cm



def camera_seen_mask(detection, size):
    """255 where the camera sees the field, 0 outside the mirror and where the ignore mask is painted. None when neither
    is set."""
    width, height = size
    mirror, ignore = detection.get("mirror_crop"), detection.get("ignore_mask")
    if not mirror and not ignore:
        return None
    seen = np.full((height, width), 255, np.uint8)
    if mirror:
        seen[:] = 0
        cv2.circle(seen, (int(round(mirror["cx"])), int(round(mirror["cy"]))), int(round(mirror["r"])), 255, -1)
    if ignore:
        painted = decode_mask(ignore["png"])
        if painted.shape != (height, width):
            painted = cv2.resize(painted, (width, height), interpolation=cv2.INTER_NEAREST)
        seen[painted > 0] = 0
    return seen


def encode_mask(mask):
    """A mask as text, to save it in the config file."""
    ok, buf = cv2.imencode(".png", np.where(mask > 0, 255, 0).astype(np.uint8))
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_mask(text):
    """The mask from that text."""
    mask = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("bad ignore mask PNG")
    return np.where(mask > 127, 255, 0).astype(np.uint8)


# ---- turning the picture the right way up (TurnOnly), and bending it (Bend). Both have:
#      crop      the box of the camera picture that is worked on (x, y, width, height)
#      valid     255 where the new picture has a camera pixel
#      labels(), mask(), colour()    change a picture of that kind

class TurnOnly:
    """For the camera with the mirror: the picture is only turned by the camera's rotation."""

    def __init__(self, capture_size, rotation=None, seen=None):
        self.rotation = rotation
        width, height = capture_size
        self._shape = (height, width)
        box = None if seen is None else cv2.boundingRect(seen)      # the box round the mirror
        self.crop = box if box and box[2] > 0 else (0, 0, width, height)
        self.valid = self._turn(np.full((height, width), 255, np.uint8))

    def _turn(self, picture):
        return picture if self.rotation is None else cv2.rotate(picture, self.rotation)

    def labels(self, labels):
        if labels.shape != self._shape:     # put the box back into a full-size picture: outside it there is no colour
            x, y, w, h = self.crop
            full = np.zeros(self._shape, np.uint8)
            full[y:y + h, x:x + w] = labels
            labels = full
        return self._turn(labels)

    def mask(self, mask):
        return self._turn(mask)

    def colour(self, picture):
        return self._turn(picture)


class Bend:
    """For a camera without a mirror: map_x and map_y say for every pixel of the new picture which camera pixel goes
    there."""

    def __init__(self, map_x, map_y, capture_size, rotation=None, outside_label=0):
        map_x, map_y = np.asarray(map_x, np.float32), np.asarray(map_y, np.float32)
        if rotation is not None:
            map_x, map_y = cv2.rotate(map_x, rotation), cv2.rotate(map_y, rotation)
        width, height = capture_size

        # the box of the camera picture that is needed
        inside = (map_x > -1) & (map_x < width) & (map_y > -1) & (map_y < height)
        if inside.any():
            xs, ys = map_x[inside], map_y[inside]
            x0, y0 = max(int(np.floor(xs.min())) - 1, 0), max(int(np.floor(ys.min())) - 1, 0)
            x1, y1 = min(int(np.ceil(xs.max())) + 2, width), min(int(np.ceil(ys.max())) + 2, height)
        else:
            x0, y0, x1, y1 = 0, 0, width, height
        self.crop = (x0, y0, x1 - x0, y1 - y0)

        # the maps, measured from the corner of that box, in the form that OpenCV is fastest with
        map_x, map_y = map_x - x0, map_y - y0
        map_x[~inside], map_y[~inside] = -10, -10
        self._smooth = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
        self._nearest = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2, nninterpolation=True)[0]
        self._outside_label = int(outside_label)
        self.valid = self._bend(np.full((y1 - y0, x1 - x0), 255, np.uint8), 0)

    def _bend(self, picture, outside):
        return cv2.remap(picture, self._nearest, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=outside)

    def labels(self, labels):
        return self._bend(labels, self._outside_label)

    def mask(self, mask):
        x, y, w, h = self.crop
        return self._bend(np.ascontiguousarray(mask[y:y + h, x:x + w]), 0)

    def colour(self, picture):
        x, y, w, h = self.crop
        return cv2.remap(picture[y:y + h, x:x + w], *self._smooth, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def topdown_maps(config):
    """The maps for a picture as if the camera looked straight down on the field: (map_x, map_y, pixels per cm)."""
    lens, topdown = config["lens"], config["topdown"]
    if topdown.get("model", "fisheye_homography") != "fisheye_homography":
        raise ValueError(f"unknown top-down model {topdown['model']!r}")
    width, height = topdown["out_size"]
    columns, rows = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pixels = np.stack([columns.ravel(), rows.ravel(), np.ones(width * height)], axis=0)

    # the line of sight that belongs to each pixel, and through the lens: the camera pixel
    sight = np.array(topdown["Hn"], np.float64) @ pixels
    in_front = sight[2] > 1e-9
    z = np.where(in_front, sight[2], 1.0)
    rays = np.stack([sight[0] / z, sight[1] / z], axis=1).reshape(-1, 1, 2)
    K, D = np.array(lens["K"], np.float64), np.array(lens["D"], np.float64)
    camera_pixels = cv2.fisheye.distortPoints(rays, K, D).reshape(-1, 2)

    map_x = camera_pixels[:, 0].reshape(height, width).astype(np.float32)
    map_y = camera_pixels[:, 1].reshape(height, width).astype(np.float32)
    bad = (~in_front).reshape(height, width) | ~np.isfinite(map_x) | ~np.isfinite(map_y)
    map_x[bad] = -1
    map_y[bad] = -1
    return map_x, map_y, topdown["px_per_cm"]


def undistort_maps(config, size):
    """The maps that take the bend of the lens out of the picture: (map_x, map_y)."""
    lens, view = config["lens"], config["undistort_view"]
    K, D = np.array(lens["K"], np.float64), np.array(lens["D"], np.float64)
    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K, D, size, np.eye(3), balance=view["balance"], fov_scale=view["fov_scale"])
    return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), new_K, size, cv2.CV_32FC1)


# ======== 10. VisionThread: takes pictures all the time
#
# Working out one picture takes longer than taking the next one. So several workers share the job:
#
#     camera -> run() -> _hand_out() -> worker 1 -\
#                                    -> worker 2 --> _collect() -> _publish() -> latest(), wait_new()
#
# A worker is a process: a program of its own, with its own Python. Pictures and results go through a "pipe".
# When all workers are busy, only the newest picture waits for one of them. Older pictures are thrown away.

def _vision_process(config_path, conn, cv_threads):
    """One vision process (cfg.VISION_PROCESSES): gets pictures through a pipe and sends back (t, Detections, seconds
    it took, error)."""
    if cv_threads is not None:
        cv2.setNumThreads(cv_threads)
    try:
        rv = RobotVision(config_path)
    except Exception as e:
        conn.send(("failed", repr(e)))
        return
    conn.send(("ready", None))
    buf = bytearray()
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            return
        t, compass, shape = job
        size = int(np.prod(shape))
        if len(buf) != size:
            buf = bytearray(size)
        conn.recv_bytes_into(buf)
        raw = np.frombuffer(buf, np.uint8).reshape(shape)
        start = time.perf_counter()
        try:
            det = analyse_frame(rv, raw, t, compass)[0]
            conn.send((t, det, time.perf_counter() - start, None))
        except Exception as e:
            conn.send((t, None, time.perf_counter() - start, repr(e)))


class VisionThread(threading.Thread):
    """Takes pictures all the time and has them worked on by cfg.VISION_WORKERS workers.

    What the rest of the program uses:
      latest()        the newest Detections
      wait_new(id)    waits for newer ones
      frame_id        the number of the newest picture
      ready           True as soon as the first picture is done

    With cfg.VISION_PROCESSES = False the workers are threads (_work) and not processes (_vision_process). It is the same
    with keep_frames = True: that also keeps the masks and the picture (last_res), for the test pages."""

    MAX_ERRORS = 10         # errors in a row after which the thread stops
    STARTUP_GRACE = 2.0     # s the camera may take to start
    REPORT_EVERY = 5.0      # s between two reports

    def __init__(self, compass, config_path=cfg.VISION_CONFIG, keep_frames=False, first_frame_id=0):
        super().__init__()
        import picamera2      # only on the Pi, so the rest can run in the simulator
        self.daemon = True
        self.running = True
        self.compass = compass
        self.keep_frames = keep_frames
        self.use_processes = cfg.VISION_PROCESSES and not keep_frames
        self._procs = []
        if self.use_processes:
            self._start_processes(config_path)

        self.rv = RobotVision(config_path)
        if self.rv.mode not in ("topdown", "radial"):
            print(f"[vision] WARNING: no distance calibration in {config_path} (mode={self.rv.mode}). "
                  f"Distances will be wrong - do the Distance calibration in test_camera.py.")
        if cfg.VISION_CV_THREADS is not None:
            cv2.setNumThreads(cfg.VISION_CV_THREADS)
        self.cap = picamera2.Picamera2()
        controls = {}
        if cfg.VISION_MAX_FPS:
            frame_us = int(1e6 / cfg.VISION_MAX_FPS)
            # a picture can't take less time than the exposure: fewer pictures per second then
            exposure_us = int(self.rv.config["camera"]["controls"].get("ExposureTime", 0))
            if exposure_us > frame_us:
                print(f"[vision] exposure {exposure_us} us is longer than a frame at {cfg.VISION_MAX_FPS} fps: "
                      f"running at {1e6 / exposure_us:.0f} fps instead")
                frame_us = exposure_us
            controls["FrameDurationLimits"] = (frame_us, frame_us)
        self.cap.configure(self.cap.create_preview_configuration(
            main={"size": self.rv.size, "format": "RGB888"}, controls=controls))
        self.rv.apply_camera(self.cap)
        self.cap.start()
        sensor_mode = (self.cap.camera_configuration().get("raw") or {}).get("size")
        print(f"[vision] picture {self.rv.size}, sensor mode {sensor_mode}, "
              f"frame time {controls.get('FrameDurationLimits')} us")

        self.cond = threading.Condition()
        self.frame_id = first_frame_id
        self.last_frame_t = time.monotonic() + self.STARTUP_GRACE
        self.detections = None
        self.last_res = None
        self.fps = 0.0
        self.ready = False
        self._new = threading.Condition()      # hands the newest camera picture to a free worker
        self._todo = None
        self._published_t = -math.inf
        self._errors = 0
        self._published = 0
        self._stats = {"captured": 0, "dropped": 0, "analyse_s": 0.0, "analysed": 0, "exposure_us": None}

    def _start_processes(self, config_path):
        """Starts the vision processes, each with a pipe to talk to it."""
        ctx = multiprocessing.get_context("spawn")
        self._idle = []
        self._waiting = None             # newest picture that came in while every process was busy
        self._dispatch = threading.Lock()
        for _ in range(max(1, cfg.VISION_WORKERS)):
            ours, theirs = ctx.Pipe()
            proc = ctx.Process(target=_vision_process, args=(config_path, theirs, cfg.VISION_CV_THREADS), daemon=True)
            proc.start()
            theirs.close()
            self._procs.append((proc, ours))

    def _send(self, conn, job):
        """Sends one picture to a process."""
        raw, t, compass = job
        try:
            conn.send((t, compass, raw.shape))
            conn.send_bytes(np.ascontiguousarray(raw).reshape(-1))      # the picture as one long row of bytes
        except (OSError, ValueError) as e:
            if self.running:
                self._failed(e)

    def _hand_out(self, raw, t):
        """Gives a new picture to a free process, or keeps it waiting."""
        job = (raw, t, self.compass())
        with self._dispatch:
            if not self._idle:
                if self._waiting is not None:
                    self._stats["dropped"] += 1
                self._waiting = job
                return
            conn = self._idle.pop()
        self._send(conn, job)

    def _collect(self):
        """Takes the results from the processes, in a thread of its own, and gives them the next picture."""
        conns = [conn for _, conn in self._procs]
        while self.running and conns:
            for conn in multiprocessing.connection.wait(conns, timeout=0.2):
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    conns.remove(conn)
                    if self.running:
                        self._failed(RuntimeError("a vision process stopped"))
                    continue
                if msg[0] == "failed":
                    conns.remove(conn)
                    self._failed(RuntimeError(f"vision process could not start: {msg[1]}"))
                    continue
                if msg[0] != "ready":
                    t, det, seconds, error = msg
                    if error is not None:
                        self._failed(RuntimeError(error))
                    else:
                        self._stats["analyse_s"] += seconds
                        self._stats["analysed"] += 1
                        self._errors = 0
                        self._publish(det, None, t)
                with self._dispatch:
                    job, self._waiting = self._waiting, None
                    if job is None:
                        self._idle.append(conn)
                if job is not None:
                    self._send(conn, job)
        if not conns and self.running:
            print("[vision] no vision processes left - stopping the camera thread")
            self.running = False

    def run(self):
        """Takes pictures until it is stopped."""
        if self.use_processes:
            threading.Thread(target=self._collect, daemon=True).start()
        else:
            for _ in range(max(1, cfg.VISION_WORKERS)):
                threading.Thread(target=self._work, daemon=True).start()
        report_t = time.monotonic()
        while self.running:
            try:
                req = self.cap.capture_request()
                try:
                    raw = req.make_array("main")
                    self._stats["exposure_us"] = req.get_metadata().get("ExposureTime")
                finally:
                    req.release()
            except Exception as e:
                if self.running:
                    self._failed(e)
                    time.sleep(0.05)
                continue
            if self.use_processes:
                self._hand_out(raw, time.monotonic())
            else:
                with self._new:
                    if self._todo is not None:
                        self._stats["dropped"] += 1
                    self._todo = (raw, time.monotonic())
                    self._new.notify()
            self._stats["captured"] += 1
            now = time.monotonic()
            if now - report_t >= self.REPORT_EVERY:
                self._report(now - report_t)
                report_t = now
        self._wake_workers()

    def _work(self):
        """One worker thread: works on the newest picture again and again."""
        while True:
            with self._new:
                self._new.wait_for(lambda: self._todo is not None or not self.running)
                if not self.running:
                    return
                raw, t = self._todo
                self._todo = None
            start = time.perf_counter()
            try:
                det, res = analyse_frame(self.rv, raw, t, self.compass())
            except Exception as e:
                self._failed(e)
                continue
            self._stats["analyse_s"] += time.perf_counter() - start
            self._stats["analysed"] += 1
            self._errors = 0
            self._publish(det, res, t)

    def _publish(self, det, res, t):
        """Makes these Detections the newest ones, unless a newer picture is done already."""
        with self.cond:
            if t <= self._published_t:      # another worker already handed out a newer picture
                return
            self._published_t = t
            self.detections = det
            self.last_res = res if self.keep_frames else None
            self.frame_id += 1
            self.cond.notify_all()
            self.last_frame_t = t
            self.ready = True
            self._published += 1

    def _failed(self, e):
        """Counts errors. After MAX_ERRORS in a row the thread stops."""
        self._errors += 1
        if self._errors == 1:
            print(f"[vision] frame failed: {e!r}")
        if self._errors >= self.MAX_ERRORS and self.running:
            print(f"[vision] {self._errors} frames failed in a row - stopping the camera thread")
            self.running = False
            self._wake_workers()

    def _stop_processes(self):
        for proc, _ in self._procs:
            proc.terminate()
        for proc, _ in self._procs:
            proc.join(timeout=1.0)
        self._procs = []

    def _wake_workers(self):
        """Lets waiting worker threads see that they should stop."""
        with self._new:
            self._new.notify_all()

    def _report(self, seconds):
        """Prints how fast the camera and the vision are."""
        st = self._stats
        with self.cond:
            published, self._published = self._published, 0
        self.fps = published / seconds
        busy_ms = 1000 * st["analyse_s"] / max(st["analysed"], 1)
        print(f"[vision] camera {st['captured'] / seconds:.0f} fps, vision {self.fps:.0f} fps, "
              f"{busy_ms:.1f} ms per picture x {cfg.VISION_WORKERS} {'processes' if self.use_processes else 'threads'}, "
              f"{st['dropped']} pictures skipped, exposure {st['exposure_us']} us")
        st.update(captured=0, dropped=0, analyse_s=0.0, analysed=0)

    def wait_new(self, last_id, timeout=None):
        """Waits for a picture newer than last_id: (its id, Detections), or (last_id, None) when the time is over."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.frame_id != last_id, timeout):
                return last_id, None
            return self.frame_id, self.detections

    def latest(self):
        """The newest Detections."""
        with self.cond:
            return self.detections

    def stop(self):
        self.running = False
        self._wake_workers()
        self._stop_processes()
        try:
            self.cap.stop()
        except Exception:
            pass

    def close(self):
        try:
            self.cap.close()
        except Exception:
            pass