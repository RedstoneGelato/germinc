#!/usr/bin/env python3
"""Camera calibration web page (colours, lens, distances). Run on the Pi:  python3 test_camera.py
It writes robot_vision_config.json, which the robot program needs."""
import argparse
import base64
import copy
import datetime
import json
import math
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
 
import cv2
import numpy as np
import picamera2

import robot_config
 
 
CAPTURE_SIZE = (640, 480)
ROTATIONS = {"NONE": None, "90_CLOCKWISE": cv2.ROTATE_90_CLOCKWISE,
             "90_COUNTERCLOCKWISE": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}
DEFAULT_ROTATION = "90_CLOCKWISE"
 
HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_FILE = os.path.join(HERE, "fisheye_calib.npz")
CALIB_FRAMES_FILE = os.path.join(HERE, "calib_frames.npz")
CAL_MAX_RMS = 3.0
TOPDOWN_FILE = os.path.join(HERE, "topdown.npz")
SETTINGS_FILE = os.path.join(HERE, "settings.json")
EXPORT_FILE = os.path.join(HERE, "robot_vision_config.json")
 
DEFAULT_CROP = {"enabled": False, "cx": CAPTURE_SIZE[0] / 2.0, "cy": CAPTURE_SIZE[1] / 2.0,
                "r": min(CAPTURE_SIZE) / 2.0}
MIN_BLOB_AREA = 280
KERNEL = np.ones((3, 3), np.uint8)
 
MAX_TOPDOWN_SIDE = 1600
ALIGN_MAX_SIDE = 1000
 
COLOURS = ["blue", "yellow", "white", "green", "orange", "orange_far"]
MASK_BGR = {"blue": (255, 90, 0), "yellow": (0, 255, 255), "white": (255, 255, 255),
            "green": (0, 200, 0), "orange": (0, 140, 255), "orange_far": (0, 90, 255)}
 
# HSV in OpenCV units: H 0-179, S 0-255, V 0-255. Starting points - tune them with the sliders.
DEFAULT_HSV = {
    "blue":   {"lo": [90, 200, 100], "hi": [110, 255, 255]},
    "yellow": {"lo": [20, 100, 100], "hi": [40, 255, 255]},
    "white":  {"lo": [0, 0, 200],    "hi": [179, 50, 255]},
    "green":  {"lo": [40, 80, 50],   "hi": [85, 255, 255]},
    "orange": {"lo": [5, 150, 150],  "hi": [18, 255, 255]},
    # the robot counts orange_far as orange only beyond vision.FAR_BALL_CM from its centre
    "orange_far": {"lo": [3, 80, 90], "hi": [16, 255, 255]},
}
HSV_LIMITS = (179, 255, 255)
 
DEFAULT_CAMERA = {"ae": True, "awb": False,
                  "exposure_us": 10000, "analogue_gain": 1.0,
                  "red_gain": 2.4, "blue_gain": 2.7,
                  "af": False, "lens_position": 12.5}
CAMERA_LIMITS = {"exposure_us": (20, 100000), "analogue_gain": (1.0, 16.0),
                 "red_gain": (0.1, 8.0), "blue_gain": (0.1, 8.0), "lens_position": (0.0, 15.0)}
 
DEFAULT_UNDISTORT = {"balance": 1.0, "fov_scale": 1.0}
UNDISTORT_LIMITS = {"balance": (0.0, 1.0), "fov_scale": (1.0, 4.0)}
 
DEFAULT_YAW = {"enabled": False, "invert": False, "offset": 0.0, "manual": 0.0}
 
 
 
def clean_hsv(entry):
    lo, hi = list(entry["lo"]), list(entry["hi"])
    if len(lo) != 3 or len(hi) != 3:
        raise ValueError("need 3 values")
    lo = [max(0, min(int(round(float(v))), m)) for v, m in zip(lo, HSV_LIMITS)]
    hi = [max(0, min(int(round(float(v))), m)) for v, m in zip(hi, HSV_LIMITS)]
    for i in range(3):
        if lo[i] > hi[i]:
            lo[i], hi[i] = hi[i], lo[i]
    return {"lo": lo, "hi": hi}
 
 
def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0
 
 
class Config:
 
    def __init__(self):
        self.lock = threading.Lock()
        self.hsv = copy.deepcopy(DEFAULT_HSV)
        self.camera = dict(DEFAULT_CAMERA)
        self.undistort = dict(DEFAULT_UNDISTORT)
        self.yaw = dict(DEFAULT_YAW)
        self.robot = None
        self.rotation = DEFAULT_ROTATION
        self.mask = None
        self.crop = dict(DEFAULT_CROP)
        self.seen_ver = 0
        self.radial = {"points": [], "coeffs": None, "r_max_px": None, "rms_cm": None}
        self.arrays = {}
        self.load()
        self._rebuild()
 
    def _rebuild(self):
        self.arrays = {n: (np.array(e["lo"], np.uint8), np.array(e["hi"], np.uint8))
                       for n, e in self.hsv.items()}
 
    def load(self):
        if not os.path.exists(SETTINGS_FILE):
            return
        try:
            with open(SETTINGS_FILE) as f:
                d = json.load(f)
            for n in COLOURS:
                if n in d.get("hsv", {}):
                    self.hsv[n] = clean_hsv(d["hsv"][n])
            for k in DEFAULT_CAMERA:
                if k in d.get("camera", {}):
                    self.camera[k] = d["camera"][k]
            self.undistort = self._clamp_undistort({**DEFAULT_UNDISTORT, **d.get("undistort", {})})
            y = {**DEFAULT_YAW, **d.get("yaw", {})}
            self.yaw = {"enabled": bool(y["enabled"]), "invert": bool(y["invert"]),
                        "offset": float(y["offset"]), "manual": max(-180.0, min(float(y["manual"]), 180.0))}
            r = d.get("robot")
            self.robot = [float(r[0]), float(r[1])] if r else None
            if d.get("rotation") in ROTATIONS:
                self.rotation = d["rotation"]
            if d.get("ignore_mask"):
                self.mask = mask_from_png(base64.b64decode(d["ignore_mask"]))
            self.crop = self._clamp_crop({**DEFAULT_CROP, **d.get("mirror_crop", {})})
            rd = d.get("radial")
            if rd:
                self.radial = {"points": [[float(a), float(b)] for a, b in rd.get("points", [])],
                               "coeffs": None, "table_px": rd.get("table_px"), "table_cm": rd.get("table_cm"),
                               "r_max_px": rd.get("r_max_px"), "rms_cm": rd.get("rms_cm"), "model": rd.get("model")}
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            print(f"[warn] could not read {SETTINGS_FILE}: {e!r} - using defaults for what failed")
 
    def save(self):
        with self.lock:
            data = {"hsv": self.hsv, "camera": self.camera, "undistort": self.undistort,
                    "yaw": self.yaw, "robot": self.robot, "rotation": self.rotation, "radial": self.radial,
                    "mirror_crop": self.crop,
                    "ignore_mask": None if self.mask is None else mask_b64(self.mask)}
        tmp = SETTINGS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, SETTINGS_FILE)
 
    def set_hsv(self, name, lo, hi):
        entry = clean_hsv({"lo": lo, "hi": hi})
        with self.lock:
            self.hsv[name] = entry
            self._rebuild()
        return entry
 
    def reset_hsv(self, name):
        return self.set_hsv(name, DEFAULT_HSV[name]["lo"], DEFAULT_HSV[name]["hi"])
 
    def set_camera(self, partial):
        with self.lock:
            cam = dict(self.camera)
            for k in ("ae", "awb", "af"):
                if k in partial:
                    cam[k] = bool(partial[k])
            for k, (lo, hi) in CAMERA_LIMITS.items():
                if k in partial:
                    cam[k] = max(lo, min(float(partial[k]), hi))
            cam["exposure_us"] = int(cam["exposure_us"])
            self.camera = cam
            return dict(cam)
 
    @staticmethod
    def _clamp_undistort(u):
        return {k: max(lo, min(float(u[k]), hi)) for k, (lo, hi) in UNDISTORT_LIMITS.items()}
 
    def set_undistort(self, partial):
        with self.lock:
            self.undistort = self._clamp_undistort({**self.undistort, **partial})
            return dict(self.undistort)
 
    def set_yaw(self, partial):
        with self.lock:
            y = dict(self.yaw)
            for k in ("enabled", "invert"):
                if k in partial:
                    y[k] = bool(partial[k])
            if "manual" in partial:
                y["manual"] = max(-180.0, min(float(partial["manual"]), 180.0))
            if "offset" in partial:
                y["offset"] = wrap180(float(partial["offset"]))
            self.yaw = y
            return dict(y)
 
    def set_robot(self, xy):
        with self.lock:
            self.robot = None if xy is None else [float(xy[0]), float(xy[1])]
 
    @staticmethod
    def _clamp_crop(c):
        w, h = CAPTURE_SIZE
        return {"enabled": bool(c["enabled"]), "cx": max(0.0, min(float(c["cx"]), w)),
                "cy": max(0.0, min(float(c["cy"]), h)), "r": max(5.0, min(float(c["r"]), max(w, h)))}
 
    def set_crop(self, partial):
        with self.lock:
            self.crop = self._clamp_crop({**self.crop, **partial})
            self.seen_ver += 1
            return dict(self.crop)
 
    def set_mask(self, mask):
        with self.lock:
            self.mask = None if mask is None or not mask.any() else mask
            self.seen_ver += 1
 
    def seen_raw(self):
        with self.lock:
            mask, crop, ver = self.mask, dict(self.crop), self.seen_ver
        if mask is None and not crop["enabled"]:
            return ver, None
        w, h = CAPTURE_SIZE
        seen = np.full((h, w), 255, np.uint8)
        if crop["enabled"]:
            seen[:] = 0
            cv2.circle(seen, (int(round(crop["cx"])), int(round(crop["cy"]))), int(round(crop["r"])), 255, -1)
        if mask is not None:
            seen[mask > 0] = 0
        return ver, seen
 
 
def mask_from_png(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("not a PNG image")
    if img.ndim == 3:
        img = img[:, :, 3] if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if (img.shape[1], img.shape[0]) != CAPTURE_SIZE:
        img = cv2.resize(img, CAPTURE_SIZE, interpolation=cv2.INTER_NEAREST)
    return np.where(img > 127, 255, 0).astype(np.uint8)
 
 
def mask_b64(mask):
    ok, buf = cv2.imencode(".png", mask)
    return base64.b64encode(buf.tobytes()).decode("ascii")
 
 
CFG = Config()
 
 
def camera_controls(c):
    ctrl = {"AeEnable": bool(c["ae"]), "AwbEnable": bool(c["awb"])}
    if not c["ae"]:
        ctrl["ExposureTime"] = int(c["exposure_us"])
        ctrl["AnalogueGain"] = float(c["analogue_gain"])
    if not c["awb"]:
        ctrl["ColourGains"] = (float(c["red_gain"]), float(c["blue_gain"]))
    ctrl["AfMode"] = 2 if c["af"] else 0
    if not c["af"]:
        ctrl["LensPosition"] = float(c["lens_position"])
    return ctrl
 
 
def frame_limits(c):
    """The same frame time the robot uses (vision.py), so colours are tuned at the exposure the robot gets."""
    frame_us = int(1e6 / robot_config.VISION_MAX_FPS)
    if not c["ae"]:
        frame_us = max(frame_us, int(c["exposure_us"]))
    return {"FrameDurationLimits": (frame_us, frame_us)}
 
 
def supported_controls(cam, ctrl):
    have = getattr(cam, "camera_controls", None)
    if not isinstance(have, dict) or not have:
        return ctrl
    return {k: v for k, v in ctrl.items() if k in have}
 
 
def has_focus(cam):
    have = getattr(cam, "camera_controls", None)
    return isinstance(have, dict) and "LensPosition" in have
 
 
def python_snippet():
    with CFG.lock:
        hsv = copy.deepcopy(CFG.hsv)
        cam = dict(CFG.camera)
    lines = ["import numpy as np", ""]
    for n in COLOURS:
        lines.append(f"LOWER_{n.upper()} = np.array({hsv[n]['lo']})")
        lines.append(f"UPPER_{n.upper()} = np.array({hsv[n]['hi']})")
    lines += ["", "# camera (picamera2); ColourGains order is (red_gain, blue_gain); AfMode 0 = manual focus at",
              "# LensPosition dioptres (1000 / mm), 2 = continuous autofocus. Drop AfMode/LensPosition on the HQ camera.",
              f"cam.set_controls({camera_controls(cam)!r})"]
    return "\n".join(lines)
 
 
 
class Heading:
    LIVE_TIMEOUT = 1.0
 
    def __init__(self):
        self.lock = threading.Lock()
        self.live = None
        self.t = 0.0
 
    def push(self, deg):
        with self.lock:
            self.live, self.t = float(deg), time.time()
 
    def read(self, manual):
        with self.lock:
            live, t = self.live, self.t
        if live is not None and time.time() - t < self.LIVE_TIMEOUT:
            return live, "imu"
        return manual, "manual"
 
 
HEADING = Heading()
 
 
def effective_yaw(raw_deg, ycfg):
    sign = -1.0 if ycfg["invert"] else 1.0
    return wrap180(sign * raw_deg - ycfg["offset"])
 
 
IMU_STATE = {"state": "off", "msg": "not started"}
 
 
def quat_to_yaw_deg(x, y, z, w):
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
 
 
def imu_loop(addr, bitbang, report):
    try:
        import board
        from adafruit_bno08x import BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_ROTATION_VECTOR
        from adafruit_bno08x.i2c import BNO08X_I2C
        if bitbang:
            import bitbangio
            scl, sda = (getattr(board, name.strip()) for name in bitbang.split(","))
            i2c = bitbangio.I2C(scl, sda)
        else:
            import busio
            i2c = busio.I2C(board.SCL, board.SDA)
        bno = BNO08X_I2C(i2c, address=addr)
        bno.enable_feature(BNO_REPORT_ROTATION_VECTOR if report == "rotation" else BNO_REPORT_GAME_ROTATION_VECTOR)
    except Exception as e:
        IMU_STATE.update(state="error", msg=f"init failed: {e!r}")
        print(f"[imu] init failed: {e!r}  -> using the manual yaw slider")
        return
    IMU_STATE.update(state="ok", msg="")
    while True:
        try:
            qx, qy, qz, qw = bno.quaternion if report == "rotation" else bno.game_quaternion
            HEADING.push(quat_to_yaw_deg(qx, qy, qz, qw))
            IMU_STATE.update(state="ok", msg="")
        except KeyError:
            time.sleep(0.01)
            continue
        except Exception as e:
            IMU_STATE.update(state="error", msg=repr(e))
            time.sleep(0.1)
            continue
        time.sleep(0.01)


# ======== What happens to every picture (capture_loop at the end of this part)
#
# This program works on the pictures only to SHOW you what the settings do. The robot itself uses vision.py, with the
# settings that you save here. For every picture:
#
#     camera picture                          "raw"
#       -> bent straight, or seen from above  only for a camera without a mirror (Pipeline)
#       -> turned the right way up            the front of the robot points up (rotate)
#       -> one mask for each colour           255 = this pixel counts as orange, ... (compute_masks)
#       -> turned with the compass            only when "align to field" is on (make_align)
#       -> goals marked                       (analyse)
#     Everything is put into S, and the web page shows it from there.

def compute_masks(frame, hsv_cfg, seen):
    """One mask for each colour: 255 where the pixel is in the colour's range of hue, saturation and value.
    seen = mask of what the camera can see: everything else gets no colour. None = the whole picture counts."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = {}
    for name in COLOURS:
        lowest, highest = hsv_cfg[name]
        mask = cv2.inRange(hsv, lowest, highest)
        if seen is not None:
            mask = cv2.bitwise_and(mask, seen)
        if name != "orange_far":        # a ball far away is only a few pixels: its specks stay, like on the robot
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)       # takes single wrong pixels away
        masks[name] = mask
    return masks


NO_BOX = [0, 0, 0, 0]


def merge_blobs(mask, min_size):
    """One box round all blobs of the mask that have at least min_size pixels: [left, top, width, height]. NO_BOX when
    there are none."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(contour) for contour in contours if cv2.contourArea(contour) >= min_size]
    if not boxes:
        return NO_BOX
    left, top = min(x for x, _, _, _ in boxes), min(y for _, y, _, _ in boxes)
    right, bottom = max(x + w for x, _, w, _ in boxes), max(y + h for _, y, _, h in boxes)
    return [left, top, right - left, bottom - top]


def analyse(frame, masks, centre, M, unseen):
    """Marks the robot, its front and the goals in the picture. Gives (picture, place of the yellow goal, place of the
    blue goal). The places are in pixels from the robot: [to the right, ahead]."""
    cx, cy = centre
    blue_box = merge_blobs(masks["blue"], MIN_BLOB_AREA)
    yellow_box = merge_blobs(masks["yellow"], MIN_BLOB_AREA)

    # a green cross on the robot, and an arrow to the front (M = how the picture was turned)
    picture = shade_unseen(frame.copy(), unseen)
    cv2.drawMarker(picture, (int(cx), int(cy)), (0, 255, 0), cv2.MARKER_CROSS, 8, 1)
    front = M[:, :2] @ np.float64([0, -1])
    cv2.arrowedLine(picture, (int(cx), int(cy)), (int(cx + 30 * front[0]), int(cy + 30 * front[1])),
                    (0, 255, 0), 1, tipLength=0.3)

    draw_box(picture, blue_box, "blue", (255, 0, 0))
    draw_box(picture, yellow_box, "yellow", (255, 0, 255))

    goalpos, own_goalpos = [0, 200], [0, -200]              # when a goal is not seen
    if yellow_box != NO_BOX:
        x, y, _, h = yellow_box
        goalpos = [x - cx, cy - (y + h / 2)]                # the left end of the goal, half way up
    if blue_box != NO_BOX:
        x, y, w, h = blue_box
        own_goalpos = [x + w - cx, cy - (y + h / 2)]        # the right end
    return picture, goalpos, own_goalpos


def draw_box(picture, box, name, colour):
    if box == NO_BOX:
        return
    x, y, w, h = box
    cv2.rectangle(picture, (x, y), (x + w, y + h), colour, 1)
    cv2.putText(picture, name, (x, max(y - 4, 10)), cv2.FONT_HERSHEY_PLAIN, 0.8, colour, 1)


def shade_unseen(img, unseen):
    """Makes the part that the camera can't see dark red."""
    if unseen is not None:
        img[unseen > 0] = (img[unseen > 0] // 4) + np.uint8([0, 0, 70])
    return img


# ---- turning the picture

def rotate(img, name):
    """The picture turned by the "camera turn" setting."""
    code = ROTATIONS[name]
    return img if code is None else cv2.rotate(img, code)


def rotate_point(pt, size, code):
    """Where a pixel is after the picture was turned. size = (width, height) before."""
    x, y = pt
    w, h = size
    if code == cv2.ROTATE_90_CLOCKWISE:
        return (h - 1 - y, x)
    if code == cv2.ROTATE_180:
        return (w - 1 - x, h - 1 - y)
    if code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        return (y, w - 1 - x)
    return (x, y)


def robot_base_point(shape, robot):
    """The pixel where the robot's middle is, before turning: where you clicked, or the middle of the picture."""
    h, w = shape[:2]
    if robot is None:
        return (w / 2.0, h / 2.0)
    return (min(max(robot[0], 0), w - 1), min(max(robot[1], 0), h - 1))


def make_align(shape, centre, angle, enabled):
    """How to turn the picture round the robot by the compass angle (degrees), so that "up" is always the same way on the
    field. Gives (M, size, centre): M = the numbers cv2.warpAffine needs, and the size and robot middle afterwards."""
    h, w = shape[:2]
    if not enabled:
        return np.float64([[1, 0, 0], [0, 1, 0]]), (w, h), centre
    cx, cy = centre
    furthest_corner = max(math.hypot(cx - x, cy - y) for x in (0, w) for y in (0, h))
    side = min(int(math.ceil(2 * furthest_corner)) + 2, ALIGN_MAX_SIDE)     # big enough for every angle
    side += side % 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    M[0, 2] += side / 2.0 - cx          # and move the robot to the middle of the new picture
    M[1, 2] += side / 2.0 - cy
    return M, (side, side), (side / 2.0, side / 2.0)


# ---- the "Masks" picture

def tag(img, text):
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_PLAIN, 1.0, (0, 0, 0), 3)
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_PLAIN, 1.0, (255, 255, 255), 1)
    return img


def build_montage(final, annotated, masks, show_bg, unseen):
    """All pictures of the Masks tab in one: the marked picture, one for each colour, and one with the pixels that are too
    bright for the camera ("clipped")."""
    h, w = annotated.shape[:2]
    scale = min(1.0, 320.0 / max(w, h))
    tw, th = max(1, int(w * scale)), max(1, int(h * scale))
    pixels = float(w * h)

    def tile(img, text, interp):
        small = img if scale == 1.0 else cv2.resize(img, (tw, th), interpolation=interp)
        small = tag(small, text)
        cv2.rectangle(small, (0, 0), (small.shape[1] - 1, small.shape[0] - 1), (90, 90, 90), 1)
        return small

    tiles = [tile(annotated.copy(), "annotated", cv2.INTER_AREA)]
    for name in COLOURS:
        mask = masks[name]
        img = final // 4 if show_bg else np.zeros_like(final)
        img[mask > 0] = MASK_BGR[name]
        shade_unseen(img, unseen)
        tiles.append(tile(img, f"{name} {100.0 * cv2.countNonZero(mask) / pixels:.1f}%", cv2.INTER_NEAREST))
    clipped = final.max(axis=2) >= 250
    img = final // 4
    img[clipped] = (255, 0, 255)
    shade_unseen(img, unseen)
    tiles.append(tile(img, f"clipped {100.0 * np.count_nonzero(clipped) / pixels:.1f}%", cv2.INTER_NEAREST))

    half = (len(tiles) + 1) // 2                                        # two rows
    tiles += [np.zeros_like(tiles[0])] * (2 * half - len(tiles))
    return np.vstack([np.hstack(tiles[:half]), np.hstack(tiles[half:])])


# ---- only for a camera without a mirror: bending the picture straight

def build_topdown_maps(Hn, out_size, K, D):
    """For every pixel of the view from above: which camera pixel goes there (the form that cv2.remap needs).
    Hn = from a pixel of the view to a line of sight, K and D = the lens."""
    w, h = out_size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    sight = Hn @ np.stack([u.ravel(), v.ravel(), np.ones(w * h)], axis=0)
    in_front = sight[2] > 1e-9
    z = np.where(in_front, sight[2], 1.0)
    rays = np.stack([sight[0] / z, sight[1] / z], axis=1).reshape(-1, 1, 2)
    camera_pixels = cv2.fisheye.distortPoints(rays, K, D).reshape(-1, 2)
    map_x = camera_pixels[:, 0].reshape(h, w).astype(np.float32)
    map_y = camera_pixels[:, 1].reshape(h, w).astype(np.float32)
    bad = (~in_front).reshape(h, w) | ~np.isfinite(map_x) | ~np.isfinite(map_y)
    map_x[bad] = -1
    map_y[bad] = -1
    return cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)


class Pipeline:
    """Holds the lens calibration and the view from above, and bends pictures with them. Our robot with the mirror doesn't
    use it: then undistort() and to_topdown() give None."""

    def __init__(self):
        self.K = self.D = None
        self.und = None
        self.topdown = None
        self.Hn = None
        self.load()

    def load(self):
        if os.path.exists(CALIB_FILE):
            d = np.load(CALIB_FILE)
            size = tuple(int(v) for v in d["size"])
            if size == CAPTURE_SIZE:
                self.set_calibration(d["K"], d["D"])
            else:
                print(f"[warn] {CALIB_FILE} was made at {size}, CAPTURE_SIZE is {CAPTURE_SIZE}: ignoring it.")
        if os.path.exists(TOPDOWN_FILE):
            d = np.load(TOPDOWN_FILE)
            if "Hn" not in d.files:
                print(f"[warn] {TOPDOWN_FILE} is from an older version - redo the top-down setup.")
            elif self.K is None:
                print(f"[warn] {TOPDOWN_FILE} needs fisheye_calib.npz - ignoring it.")
            else:
                self.set_topdown(d["Hn"], tuple(int(v) for v in d["out_size"]), float(d["px_per_cm"]), save=False)

    def set_calibration(self, K, D):
        self.K, self.D = K, D
        self.rebuild_undistort()

    def rebuild_undistort(self):
        if self.K is None:
            return
        u = CFG.undistort
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            self.K, self.D, CAPTURE_SIZE, np.eye(3), balance=u["balance"], fov_scale=u["fov_scale"])
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(
            self.K, self.D, np.eye(3), new_K, CAPTURE_SIZE, cv2.CV_16SC2)
        self.und = (m1, m2, new_K)

    def set_topdown(self, Hn, out_size, px_per_cm, save=True):
        m1, m2 = build_topdown_maps(Hn, out_size, self.K, self.D)
        self.topdown = (m1, m2, out_size, px_per_cm)
        self.Hn = Hn
        if save:
            np.savez(TOPDOWN_FILE, Hn=Hn, out_size=np.array(out_size), px_per_cm=px_per_cm)

    def clear_topdown(self):
        self.topdown = None
        self.Hn = None
        if os.path.exists(TOPDOWN_FILE):
            os.remove(TOPDOWN_FILE)

    def undistort(self, raw):
        u = self.und
        if u is None:
            return None
        return cv2.remap(raw, u[0], u[1], cv2.INTER_LINEAR)

    def to_topdown(self, raw):
        td = self.topdown
        if td is None:
            return None
        return cv2.remap(raw, td[0], td[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


class Shared:
    """The newest pictures and results. The capture loop writes them, and the web page reads them. lock = only one of the two
    at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.fid = 0
        self.fps = 0.0
        self.raw = self.undist = self.topdown = self.final = self.detect_img = None
        self.masks = None
        self.unseen = None
        self.goalpos = self.own_goalpos = None
        self.meta = {}
        self.yaw_info = {}
        self.canvas = None
        self.obj = []
        self.img = []
        self.board = None
        self.rms = None
        self.snapshot = None


P = Pipeline()
S = Shared()
CAM = None


_SEEN_CACHE = {"key": None, "mask": None}


def seen_in_robot_frame(kind, rot):
    """The mask of what the camera can see (mirror circle and painted mask), bent and turned like the picture. Kept until
    one of those settings changes."""
    ver, seen = CFG.seen_raw()
    maps = {"topdown": P.topdown, "undistort": P.und}.get(kind)
    key = (ver, kind, id(maps), rot)
    if _SEEN_CACHE["key"] != key:
        out = None
        if seen is not None:
            if maps is not None:
                seen = cv2.remap(seen, maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)
            out = rotate(seen, rot)
        _SEEN_CACHE.update(key=key, mask=out)
    return _SEEN_CACHE["mask"]


# ---- the loop

def capture_loop(cam):
    """Takes pictures all the time and works on each one."""
    pictures, since = 0, time.time()
    while True:
        req = cam.capture_request()
        try:
            raw = req.make_array("main")
            metadata = req.get_metadata()
        finally:
            req.release()
        process_picture(raw, metadata)

        pictures += 1
        now = time.time()
        if now - since >= 1.0:
            with S.lock:
                S.fps = pictures / (now - since)
            pictures, since = 0, now


def process_picture(raw, metadata):
    """Everything that happens to one picture (see the overview at the top of this part)."""
    # 1. bent straight, or seen from above. With the mirror: the picture as it is
    undistorted, topdown = P.undistort(raw), P.to_topdown(raw)
    base, kind = choose_base(raw, undistorted, topdown)

    # 2. turned the right way up. The robot's middle turns with it
    rot = CFG.rotation
    robot_frame = rotate(base, rot)
    h, w = robot_frame.shape[:2]
    if CFG.robot is None:
        centre = (w / 2.0, h / 2.0)
    else:
        clicked = robot_base_point(base.shape, CFG.robot)
        centre = rotate_point(clicked, (base.shape[1], base.shape[0]), ROTATIONS[rot])

    # 3. the colours
    seen = seen_in_robot_frame(kind, rot)
    masks = compute_masks(robot_frame, CFG.arrays, seen)
    unseen = None if seen is None else cv2.bitwise_not(seen)

    # 4. turned with the compass
    yaw = CFG.yaw
    yaw_raw, yaw_source = HEADING.read(yaw["manual"])
    yaw_effective = effective_yaw(yaw_raw, yaw)
    M, size, centre = make_align(robot_frame.shape, centre, yaw_effective, yaw["enabled"])
    final = robot_frame
    if yaw["enabled"]:
        final = cv2.warpAffine(robot_frame, M, size, flags=cv2.INTER_LINEAR)
        masks = {name: cv2.warpAffine(mask, M, size, flags=cv2.INTER_NEAREST) for name, mask in masks.items()}
        if unseen is not None:
            unseen = cv2.warpAffine(unseen, M, size, flags=cv2.INTER_NEAREST)

    # 5. the goals
    annotated, goalpos, own_goalpos = analyse(final, masks, centre, M, unseen)

    # 6. for the web page
    gains = metadata.get("ColourGains") or (None, None)
    with S.lock:
        S.raw, S.undist, S.topdown = raw, undistorted, topdown
        S.final, S.detect_img, S.masks, S.unseen = final, annotated, masks, unseen
        S.goalpos, S.own_goalpos = goalpos, own_goalpos
        S.meta = {"exposure_us": metadata.get("ExposureTime"), "analogue_gain": metadata.get("AnalogueGain"),
                  "red_gain": gains[0], "blue_gain": gains[1], "lens_position": metadata.get("LensPosition")}
        S.yaw_info = {"raw": yaw_raw, "source": yaw_source, "effective": yaw_effective, "enabled": yaw["enabled"]}
        S.canvas = [size[0], size[1]]
        S.fid += 1


def choose_base(raw, undistorted, topdown):
    """Which picture the colours are searched in: (picture, name of its kind)."""
    with CFG.lock:
        has_mirror_table = bool(CFG.radial.get("table_px"))
    if has_mirror_table:
        return raw, "radial"
    if topdown is not None:
        return topdown, "topdown"
    if undistorted is not None:
        return undistorted, "undistort"
    return raw, "raw"


def make_camera():
    cam = picamera2.Picamera2()
    config = cam.create_preview_configuration(main={"size": CAPTURE_SIZE, "format": "RGB888"})
    cam.configure(config)
    cam.set_controls(supported_controls(cam, {**camera_controls(CFG.camera), **frame_limits(CFG.camera)}))
    print("[camera] focus:", ("autofocus" if CFG.camera["af"] else f"manual {CFG.camera['lens_position']:.2f} dioptres")
          if has_focus(cam) else "this camera has no focus control (setting ignored)")
    cam.start()
    return cam
 
 
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
 
 
def label(img, text):
    out = img.copy()
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_PLAIN, 1.0, (0, 0, 255), 1)
    return out
 
 
def find_board(gray, cols, rows, fast=False):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + (cv2.CALIB_CB_FAST_CHECK if fast else 0)
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if found:
        return True, corners
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            return True, corners.astype(np.float32)
    if fast:
        return False, None
    big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(big, (cols, rows), cv2.CALIB_CB_NORMALIZE_IMAGE
                                                     + cv2.CALIB_CB_EXHAUSTIVE)
        if found:
            return True, (corners / 2.0).astype(np.float32)
    found, corners = cv2.findChessboardCorners(big, (cols, rows), flags)
    if found:
        return True, (corners / 2.0).astype(np.float32)
    return False, None
 
 
def cal_add(cols, rows):
    with S.lock:
        raw = S.raw
        board = S.board
        have = len(S.obj)
    if raw is None:
        return {"ok": False, "msg": "No frame yet."}
    if have and board != (cols, rows):
        return {"ok": False, "msg": f"Board size changed (was {board[0]}x{board[1]}). Press Reset first."}
 
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    found, corners = find_board(gray, cols, rows)
    if not found:
        return {"ok": False, "msg": "Checkerboard not detected - not saved."}
    corners = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), SUBPIX)
 
    objp = np.zeros((1, cols * rows, 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    with S.lock:
        S.obj.append(objp)
        S.img.append(corners.reshape(1, -1, 2).astype(np.float32))
        try:
            np.savez(CALIB_FRAMES_FILE, img=np.array(S.img, dtype=object), cols=cols, rows=rows,
                     size=np.array(CAPTURE_SIZE), allow_pickle=True)
        except Exception as e:
            print(f"[warn] couldn't save {CALIB_FRAMES_FILE}: {e!r}")
        S.board = (cols, rows)
        n = len(S.obj)
    return {"ok": True, "msg": f"Saved frame {n}."}
 
 
CAL_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
CAL_FLAGS = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv2.fisheye.CALIB_FIX_SKEW + cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
 
 
CAL_F_SCALES = (1.0, 0.7, 1.4, 0.5, 2.0)
 
 
def _cal_guess_K(scale=1.0):
    f = scale * min(CAPTURE_SIZE) / np.pi
    return np.array([[f, 0, CAPTURE_SIZE[0] / 2], [0, f, CAPTURE_SIZE[1] / 2], [0, 0, 1]], np.float64)
 
 
_CAL_SCALE = [1.0]
 
 
def _cal(obj, img):
    return cv2.fisheye.calibrate(obj, img, CAPTURE_SIZE, _cal_guess_K(_CAL_SCALE[0]), np.zeros((4, 1)), None, None,
                                 CAL_FLAGS, CAL_CRIT)
 
 
def _robust_calibrate(obj, img, min_frames=8):
    keep = list(range(len(obj)))
    for i in list(keep):
        try:
            _cal([obj[i]], [img[i]])
        except cv2.error:
            keep.remove(i)
    while len(keep) >= min_frames:
        try:
            rms, K, D, rv, tv = _cal([obj[i] for i in keep], [img[i] for i in keep])
        except cv2.error:
            for i in list(keep):
                trial = [j for j in keep if j != i]
                try:
                    _cal([obj[j] for j in trial], [img[j] for j in trial])
                    keep = trial
                    break
                except cv2.error:
                    continue
            else:
                return None
            continue
        errs = []
        for n, i in enumerate(keep):
            p, _ = cv2.fisheye.projectPoints(obj[i].astype(np.float64), rv[n], tv[n], K, D)
            errs.append(float(np.sqrt(np.mean(np.sum((p - img[i]) ** 2, axis=2)))))
        worst = int(np.argmax(errs))
        if errs[worst] > 3 * max(float(np.median(errs)), 0.3) and len(keep) > min_frames:
            del keep[worst]
            continue
        return rms, K, D, keep
    return None
 
 
def cal_run():
    with S.lock:
        obj, img = list(S.obj), list(S.img)
    if len(obj) < 10:
        return {"ok": False, "msg": f"Need at least 10 frames (have {len(obj)}); 15-25 is better."}
    res = None
    for scale in CAL_F_SCALES:
        _CAL_SCALE[0] = scale
        r = _robust_calibrate(obj, img)
        if r is not None and (res is None or (r[0], -len(r[3])) < (res[0], -len(res[3]))):
            res = r
        if res is not None and res[0] < 1.0:
            break
    if res is not None and res[0] > CAL_MAX_RMS:
        return {"ok": False, "msg": f"Calibration fit is bad (RMS {res[0]:.1f}px, needs < {CAL_MAX_RMS:.0f}) - NOT saved. "
                                    f"Check cols/rows = INNER corners of your board, then Reset and retake. If it keeps "
                                    f"failing, send calib_frames.npz."}
    if res is None:
        return {"ok": False, "msg": "Calibration failed even after dropping bad frames. Reset and retake: board flat, "
                                    "big in the image, not edge-on, many positions."}
    rms, K, D, keep = res
    dropped = len(obj) - len(keep)
    obj, img = [obj[i] for i in keep], [img[i] for i in keep]
 
    np.savez(CALIB_FILE, K=K, D=D, size=np.array(CAPTURE_SIZE))
    P.set_calibration(K, D)
    had_topdown = P.topdown is not None
    P.clear_topdown()
    with S.lock:
        S.obj, S.img, S.rms = obj, img, float(rms)
    msg = f"Calibrated with {len(obj)} frames, RMS {rms:.3f}px (aim for < ~1). Saved fisheye_calib.npz."
    if dropped:
        msg += f" Dropped {dropped} ill-conditioned frame(s)."
    if had_topdown:
        msg += " Old top-down setup was cleared - redo it."
    return {"ok": True, "msg": msg}
 
 
def td_apply(body):
    if P.K is None:
        return {"ok": False, "msg": "Calibrate the lens first."}
    with S.lock:
        have_snapshot = S.snapshot is not None
    if not have_snapshot:
        return {"ok": False, "msg": "Freeze a snapshot first."}
    try:
        pts = np.float64(body["points"])
        w_cm, h_cm = float(body["w_cm"]), float(body["h_cm"])
        ppc, margin_cm = float(body["px_per_cm"]), float(body["margin_cm"])
    except (KeyError, ValueError, TypeError):
        return {"ok": False, "msg": "Bad input."}
    if pts.shape != (4, 2):
        return {"ok": False, "msg": "Need exactly 4 points."}
    if min(w_cm, h_cm, ppc) <= 0 or margin_cm < 0:
        return {"ok": False, "msg": "Width, height and px/cm must be positive."}
 
    m, w, h = margin_cm * ppc, w_cm * ppc, h_cm * ppc
    out_size = (int(w + 2 * m), int(h + 2 * m))
    if max(out_size) > MAX_TOPDOWN_SIDE:
        return {"ok": False, "msg": f"Output would be {out_size[0]}x{out_size[1]} px - lower px/cm or margin."}
    dst = np.float64([[m, m], [m + w, m], [m + w, m + h], [m, m + h]])
 
    norm = cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2), P.K, P.D).reshape(-1, 2)
    Hn, _ = cv2.findHomography(dst, norm, 0)
    if Hn is None or not np.all(np.isfinite(Hn)):
        return {"ok": False, "msg": "Points are degenerate - pick 4 distinct corners."}
    corner_depth = Hn @ np.vstack([dst.T, np.ones(4)])
    if np.any(corner_depth[2] <= 0) or np.ptp(np.sign(corner_depth[2])) != 0:
        return {"ok": False, "msg": "Corner order looks wrong (use TL, TR, BR, BL as seen in the frozen image)."}
    try:
        P.set_topdown(Hn, out_size, ppc)
    except cv2.error as e:
        return {"ok": False, "msg": f"Could not build the top-down map: {str(e).strip().splitlines()[-1]}"}
    CFG.set_robot(None)
    CFG.save()
    return {"ok": True, "msg": f"Top-down saved: {out_size[0]}x{out_size[1]} px at {ppc} px/cm. "
                               "Robot centre reset to the image centre - set it in the Heading panel."}
 
 
 
def api_hsv(body):
    name = body.get("name")
    if name not in COLOURS:
        return {"ok": False, "msg": "Unknown colour."}
    try:
        entry = CFG.set_hsv(name, body["lo"], body["hi"])
    except (KeyError, ValueError, TypeError):
        return {"ok": False, "msg": "Bad HSV values."}
    if body.get("save"):
        CFG.save()
    return {"ok": True, "hsv": entry}
 
 
def api_hsv_reset(body):
    name = body.get("name")
    if name not in COLOURS:
        return {"ok": False, "msg": "Unknown colour."}
    entry = CFG.reset_hsv(name)
    CFG.save()
    return {"ok": True, "hsv": entry, "msg": f"{name} reset to defaults."}

 
 
PICK_MARGIN = (3, 15, 15)   # H, S, V added round the sampled pixels when a range is made from them
PICKS = []                  # one array of HSV pixels (N x 3) per click on the picture
 
 
def pick_source(mode, x, y):
    """Image behind the view `mode` and the pixel in it that the click at (x, y) lands on."""
    with S.lock:
        raw, und, td, final = S.raw, S.undist, S.topdown, S.final
    if mode == "masks":
        if final is None:
            return None, x, y
        # every montage tile is `final` scaled down the same way build_montage does it
        h, w = final.shape[:2]
        scale = min(1.0, 320.0 / max(w, h))
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))
        return final, (x % tw) / scale, (y % th) / scale
    flat = und if und is not None else raw
    img = {"detect": final, "raw": raw, "calib": raw, "undistorted": flat,
           "topdown": td if td is not None else flat}.get(mode)
    return img, x, y
 
 
def hsv_range(pixels, margin=PICK_MARGIN):
    """lo/hi covering the 2nd-98th percentile of `pixels` (N x 3 HSV) plus `margin`.
    Hue is measured round its circular mean, so reds either side of 0/179 stay together.
    Returns (entry, note); note says when the hue range ran past 0 or 179 and was cut there."""
    pixels = np.asarray(pixels, np.float64).reshape(-1, 3)
    ang = np.radians(pixels[:, 0] * 2.0)
    ref = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0
    rel = (pixels[:, 0] - ref + 90.0) % 180.0 - 90.0
    h_lo = ref + np.percentile(rel, 2) - margin[0]
    h_hi = ref + np.percentile(rel, 98) + margin[0]
    note = ""
    if h_hi - h_lo >= HSV_LIMITS[0] / 2:   # hue this spread out (white, grey, black) means any hue
        h_lo, h_hi = 0, HSV_LIMITS[0]
    elif h_lo < 0 or h_hi > HSV_LIMITS[0]:
        note = "hue runs past 0/179, the range is cut there (the HSV sliders cannot wrap)"
    lo, hi = [h_lo], [h_hi]
    for c in (1, 2):
        lo.append(np.percentile(pixels[:, c], 2) - margin[c])
        hi.append(np.percentile(pixels[:, c], 98) + margin[c])
    return clean_hsv({"lo": lo, "hi": hi}), note
 
 
def api_pick(body):
    try:
        x, y = float(body["x"]), float(body["y"])
        size = max(1, min(int(body.get("size", 5)), 41))
    except (KeyError, ValueError, TypeError):
        return {"ok": False, "msg": "Bad pick position."}
    img, px, py = pick_source(body.get("mode"), x, y)
    if img is None:
        return {"ok": False, "msg": "No picture in this view yet."}
    h, w = img.shape[:2]
    cx, cy = int(min(max(px, 0), w - 1)), int(min(max(py, 0), h - 1))
    r = size // 2
    patch = cv2.cvtColor(img[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1], cv2.COLOR_BGR2HSV)
    hsv = cv2.cvtColor(img[cy:cy + 1, cx:cx + 1], cv2.COLOR_BGR2HSV)[0, 0]
    PICKS.append(patch.reshape(-1, 3))
    with CFG.lock:
        arrays = dict(CFG.arrays)
    share = {}
    for name in COLOURS:
        lo, hi = arrays[name]
        n = cv2.countNonZero(cv2.inRange(patch, lo, hi))
        if n:
            share[name] = round(100.0 * n / (patch.shape[0] * patch.shape[1]))
    pooled = np.concatenate(PICKS)
    rng, note = hsv_range(pooled)
    b, g, rr = (int(v) for v in img[cy, cx])
    return {"ok": True, "rgb": [rr, g, b], "hsv": [int(v) for v in hsv],
            "inside": [n for n in COLOURS if np.all(hsv >= arrays[n][0]) and np.all(hsv <= arrays[n][1])],
            "patch": hsv_range(patch, (0, 0, 0))[0], "patch_px": [patch.shape[1], patch.shape[0]],
            "share": share, "n": len(PICKS), "pixels": int(len(pooled)), "range": rng, "note": note}
 
 
def api_pick_apply(body):
    name, how = body.get("name"), body.get("how")
    if name not in COLOURS or how not in ("set", "widen"):
        return {"ok": False, "msg": "Unknown colour."}
    if not PICKS:
        return {"ok": False, "msg": "No samples yet - tick Colour picker and click the picture."}
    rng, note = hsv_range(np.concatenate(PICKS))
    if how == "widen":
        with CFG.lock:
            cur = CFG.hsv[name]
        rng = {"lo": [min(a, b) for a, b in zip(cur["lo"], rng["lo"])],
               "hi": [max(a, b) for a, b in zip(cur["hi"], rng["hi"])]}
    entry = CFG.set_hsv(name, rng["lo"], rng["hi"])
    CFG.save()
    msg = f"{name} now H {entry['lo'][0]}-{entry['hi'][0]}  S {entry['lo'][1]}-{entry['hi'][1]}  V {entry['lo'][2]}-{entry['hi'][2]}."
    if note:
        msg += f" Note: {note}."
    return {"ok": True, "hsv": entry, "msg": msg}
 
 
def api_pick_clear(undo):
    if undo and PICKS:
        PICKS.pop()
    elif not undo:
        PICKS.clear()
    return {"ok": True, "n": len(PICKS)}
 
 
def api_camera(body):
    partial = {k: v for k, v in body.items() if k in DEFAULT_CAMERA}
    with CFG.lock:
        cur = dict(CFG.camera)
    with S.lock:
        meta = dict(S.meta)
 
    if partial.get("ae") is False and cur["ae"]:
        for k in ("exposure_us", "analogue_gain"):
            if k not in partial and meta.get(k):
                partial[k] = meta[k]
    if partial.get("awb") is False and cur["awb"]:
        for k in ("red_gain", "blue_gain"):
            if k not in partial and meta.get(k):
                partial[k] = meta[k]
    if partial.get("af") is False and cur["af"] and "lens_position" not in partial \
            and meta.get("lens_position") is not None:
        partial["lens_position"] = meta["lens_position"]
 
    try:
        new = CFG.set_camera(partial)
    except (ValueError, TypeError):
        return {"ok": False, "msg": "Bad camera values."}
    try:
        CAM.set_controls(supported_controls(CAM, {**camera_controls(new), **frame_limits(new)}))
    except Exception as e:
        return {"ok": False, "msg": f"Camera rejected controls: {e!r}", "camera": new}
    if body.get("save"):
        CFG.save()
    return {"ok": True, "camera": new}
 
 
def api_undistort(body):
    try:
        u = CFG.set_undistort({k: body[k] for k in UNDISTORT_LIMITS if k in body})
    except (ValueError, TypeError):
        return {"ok": False, "msg": "Bad values."}
    P.rebuild_undistort()
    if body.get("save"):
        CFG.save()
    return {"ok": True, "undistort": u}
 
 
def api_heading(body):
    try:
        y = CFG.set_yaw({k: body[k] for k in ("enabled", "invert", "manual") if k in body})
    except (ValueError, TypeError):
        return {"ok": False, "msg": "Bad values."}
    if body.get("save"):
        CFG.save()
    return {"ok": True, "yaw": y}
 
 
def api_heading_zero():
    ycfg = CFG.yaw
    raw, src = HEADING.read(ycfg["manual"])
    sign = -1.0 if ycfg["invert"] else 1.0
    CFG.set_yaw({"offset": sign * raw})
    CFG.save()
    return {"ok": True, "msg": f"Current heading ({raw:.1f} deg, {src}) is now 'forward'."}
 
 
def api_mask(body):
    if body.get("clear"):
        CFG.set_mask(None)
        CFG.save()
        return {"ok": True, "msg": "Ignore mask cleared."}
    try:
        data = base64.b64decode(str(body["png"]).split(",", 1)[-1])
        mask = mask_from_png(data)
    except (KeyError, ValueError, TypeError) as e:
        return {"ok": False, "msg": f"Bad mask image: {e}"}
    CFG.set_mask(mask)
    CFG.save()
    return {"ok": True, "share": float(np.count_nonzero(mask)) / mask.size}
 
 
def mask_png():
    w, h = CAPTURE_SIZE
    with CFG.lock:
        mask = CFG.mask
    img = np.zeros((h, w, 4), np.uint8)
    if mask is not None:
        img[mask > 0] = (0, 0, 255, 255)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()
 
 
def api_crop(body):
    partial = {k: body[k] for k in ("enabled", "cx", "cy", "r") if k in body}
    if body.get("centre"):
        with CFG.lock:
            robot, radial = CFG.robot, CFG.radial.get("table_px")
        if robot and radial:
            partial["cx"], partial["cy"] = robot
        else:
            partial["cx"], partial["cy"] = CAPTURE_SIZE[0] / 2.0, CAPTURE_SIZE[1] / 2.0
    try:
        crop = CFG.set_crop(partial)
    except (ValueError, TypeError):
        return {"ok": False, "msg": "Bad values."}
    if body.get("save"):
        CFG.save()
    return {"ok": True, "crop": crop}
 
 
def api_rotation(body):
    name = body.get("rotation")
    if name not in ROTATIONS:
        return {"ok": False, "msg": f"Unknown rotation {name!r}."}
    with CFG.lock:
        CFG.rotation = name
    CFG.save()
    return {"ok": True, "msg": f"Camera rotation set to {name}. Export again so the robot uses it."}


def api_robot(body):
    if body.get("reset"):
        CFG.set_robot(None)
        CFG.save()
        return {"ok": True, "msg": "Robot centre reset to the image centre."}
    try:
        x, y = float(body["x"]), float(body["y"])
    except (KeyError, ValueError, TypeError):
        return {"ok": False, "msg": "Bad position."}
    CFG.set_robot([x, y])
    CFG.save()
    return {"ok": True, "msg": f"Robot centre set to ({x:.0f}, {y:.0f}) in the top-down image."}
 
RADIAL_DEGREE = 3
 
 
def _raw_centre(raw):
    with CFG.lock:
        robot = CFG.robot
    return robot_base_point(raw.shape, robot)
 
 
BALL_RADIUS_CM = 2.1
 
 
def api_radial_add(body):
    try:
        cm = float(body["cm"])
        cam_h = float(body["cam_h"])
    except (KeyError, ValueError, TypeError):
        return {"ok": False, "msg": "Type the camera height and the ball's real distance (cm) first."}
    if cam_h <= BALL_RADIUS_CM + 1:
        return {"ok": False, "msg": "Camera height = lens to floor in cm (must be well above the ball's centre)."}
    cm = cm * cam_h / (cam_h - BALL_RADIUS_CM)
    with S.lock:
        raw = None if S.raw is None else S.raw.copy()
    if raw is None:
        return {"ok": False, "msg": "No frame yet."}
    with CFG.lock:
        lo, hi = CFG.arrays["orange"]
    mask = cv2.inRange(cv2.cvtColor(raw, cv2.COLOR_BGR2HSV), lo, hi)
    _, seen = CFG.seen_raw()
    if seen is not None:
        mask = cv2.bitwise_and(mask, seen)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"ok": False, "msg": "No orange ball found - check the orange HSV range (Masks tab)."}
    c = max(contours, key=cv2.contourArea)
    m = cv2.moments(c)
    if m["m00"] <= 0:
        return {"ok": False, "msg": "Ball blob too small."}
    bx, by = m["m10"] / m["m00"], m["m01"] / m["m00"]
    cx, cy = _raw_centre(raw)
    r_px = float(np.hypot(bx - cx, by - cy))
    with CFG.lock:
        pts = CFG.radial["points"] + [[r_px, cm]]
        CFG.radial = {**CFG.radial, "points": pts}
    CFG.save()
    return {"ok": True, "msg": f"Point {len(pts)}: {float(body['cm']):.1f} cm ball = {cm:.1f} cm on the floor = "
                               f"{r_px:.1f} px from the robot centre."}
 
 
def api_radial_undo():
    with CFG.lock:
        pts = CFG.radial["points"][:-1]
        CFG.radial = {**CFG.radial, "points": pts}
    CFG.save()
    return {"ok": True, "msg": f"{len(pts)} point(s) left."}
 
 
def api_radial_reset():
    with CFG.lock:
        CFG.radial = {"points": [], "coeffs": None, "table_px": None, "table_cm": None, "r_max_px": None,
                      "rms_cm": None, "model": None}
    CFG.save()
    return {"ok": True, "msg": "Distance calibration cleared."}
 
 
def _fit_tan(r, d):
    best = None
    r_max = float(r.max())
    for b in np.linspace(0.05, 1.55, 600) / r_max:
        t = np.tan(b * r)
        a = float(np.dot(t, d) / max(np.dot(t, t), 1e-12))
        sse = float(np.sum((a * t - d) ** 2))
        if best is None or sse < best[0]:
            best = (sse, a, float(b))
    return best
 
 
def api_radial_fit():
    with CFG.lock:
        pts = list(CFG.radial["points"])
    if len(pts) < 4:
        return {"ok": False, "msg": f"Need at least 4 points (have {len(pts)}); 8-12 spread from close to far is better."}
    r = np.array([p[0] for p in pts]); d = np.array([p[1] for p in pts])
    r_max = float(r.max())
    grid = np.linspace(0.0, r_max, 256)
    _, a, b = _fit_tan(r, d)
    curves = {"fisheye a*tan(b*px)": (a * np.tan(b * grid), a * np.tan(b * r))}
    deg = min(RADIAL_DEGREE, len(pts) - 1)
    rr, dd = np.concatenate([[0.0], r]), np.concatenate([[0.0], d])
    coeffs = np.polyfit(rr, dd, deg, w=np.concatenate([[3.0], np.ones(len(r))]))
    poly_grid = np.polyval(coeffs, grid)
    if np.all(np.diff(poly_grid) > 0):
        curves[f"polynomial (degree {deg})"] = (poly_grid, np.polyval(coeffs, r))
    name, (table, fit) = min(curves.items(), key=lambda kv: float(np.mean((kv[1][1] - d) ** 2)))
    rms = float(np.sqrt(np.mean((fit - d) ** 2)))
    worst = int(np.argmax(np.abs(fit - d)))
    with CFG.lock:
        CFG.radial = {**CFG.radial, "coeffs": None, "table_px": grid.tolist(), "table_cm": table.tolist(),
                      "r_max_px": r_max, "rms_cm": rms, "model": name}
    CFG.save()
    return {"ok": True, "msg": f"Fitted ({name}) through {len(pts)} points: {rms:.1f} cm off on average (worst: point "
                               f"{worst + 1}, {abs(fit[worst] - d[worst]):.1f} cm). Valid out to {r_max:.0f} px "
                               f"= {table[-1]:.0f} cm. Press Generate config file to use it on the robot."}
 
 
def radial_rings(img, robot_centre_xy):
    with CFG.lock:
        rd = dict(CFG.radial)
    if not rd.get("table_px"):
        return img
    grid, dist = np.array(rd["table_px"]), np.maximum.accumulate(np.array(rd["table_cm"]))
    cx, cy = (int(round(v)) for v in robot_centre_xy)
    for cm in range(20, int(dist[-1]) + 1, 20):
        rp = int(round(np.interp(cm, dist, grid)))
        cv2.circle(img, (cx, cy), rp, (0, 255, 255), 1)
        cv2.putText(img, f"{cm}", (cx + rp + 2, cy), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 255, 255), 1)
    for r_px, cm in rd["points"]:
        cv2.circle(img, (cx, cy), int(round(r_px)), (255, 0, 255), 1)
    return img
 
 
def build_export():
    with CFG.lock:
        hsv = copy.deepcopy(CFG.hsv)
        cam = dict(CFG.camera)
        und = dict(CFG.undistort)
        yaw = dict(CFG.yaw)
        robot = CFG.robot
        rotation = CFG.rotation
        radial = dict(CFG.radial)
        mask = CFG.mask
        crop = dict(CFG.crop)
    td = P.topdown
    controls = {k: (list(v) if isinstance(v, tuple) else v) for k, v in camera_controls(cam).items()}
    return {
        "version": 1,
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "capture_size": list(CAPTURE_SIZE),
        "rotation": rotation,
        "camera": {**cam, "controls": controls},
        "hsv": hsv,
        "detection": {"ignore_cm": None, "ignore_box": None,
                      "ignore_mask": None if mask is None else {"size": list(CAPTURE_SIZE), "png": mask_b64(mask)},
                      "mirror_crop": None if not crop["enabled"] else {k: crop[k] for k in ("cx", "cy", "r")},
                      "min_blob_area": MIN_BLOB_AREA, "morph_kernel": int(KERNEL.shape[0])},
        "lens": None if P.K is None else {"K": P.K.tolist(), "D": P.D.tolist(), "size": list(CAPTURE_SIZE)},
        "undistort_view": und,
        "topdown": None if (td is None or P.Hn is None) else
                   {"Hn": np.asarray(P.Hn).tolist(), "out_size": list(td[2]), "px_per_cm": td[3]},
        "robot_centre": robot,
        "radial": None if not radial.get("table_px") else {"table_px": radial["table_px"], "table_cm": radial["table_cm"],
                                                           "r_max_px": radial["r_max_px"], "model": radial.get("model")},
        "heading": {"align_to_field": yaw["enabled"], "invert": yaw["invert"], "offset_deg": yaw["offset"]},
    }
 
 
def api_export():
    data = build_export()
    tmp = EXPORT_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, EXPORT_FILE)
    parts = ["HSV (5 colours)", "camera exposure/white balance/focus", "blob size", "heading settings"]
    notes = []
    det = data["detection"]
    parts.append("painted ignore mask" if det["ignore_mask"] else "no ignore mask (nothing painted)")
    if det["mirror_crop"]:
        parts.append("mirror crop")
    if data["radial"]:
        parts.append("distance calibration (raw fisheye: direction + calibrated distance, no undistortion)")
        return {"ok": True, "msg": f"Wrote {EXPORT_FILE} with: {', '.join(parts)}."}
    if data["lens"]:
        parts.append("lens calibration")
    else:
        notes.append("no lens calibration yet - the robot would use raw frames")
    if data["topdown"]:
        parts.append("top-down mapping")
    else:
        notes.append("no top-down setup yet")
    msg = f"Wrote {EXPORT_FILE} with: {', '.join(parts)}."
    if notes:
        msg += " Missing: " + "; ".join(notes) + "."
    return {"ok": True, "msg": msg}
 
 
 
PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Robot camera test</title>
<style>
 body{margin:0;padding:16px;background:#111;color:#eee;font:14px system-ui,sans-serif;display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
 #left{flex:1 1 560px;max-width:980px}
 #bar{display:flex;flex-wrap:wrap;align-items:center;gap:4px 12px;margin-bottom:8px}
 #wrap{position:relative;background:#000;width:100%;min-height:120px}
 #view{width:100%;display:block}
 #ov{position:absolute;left:0;top:0;pointer-events:none}
 #wrap.pick{cursor:crosshair;outline:2px solid #f80}
 #wrap.paint{cursor:none;outline:2px solid #f33;touch-action:none}
 #right{flex:0 0 360px;display:flex;flex-direction:column;gap:10px}
 .tabs button{padding:6px 10px;margin:0 4px 0 0;background:#222;color:#eee;border:1px solid #444;border-radius:4px;cursor:pointer}
 .tabs button.on{background:#2a6;border-color:#2a6}
 details{border:1px solid #444;border-radius:6px;padding:6px 10px}
 summary{cursor:pointer;color:#9cf;font-weight:600}
 button.a{padding:5px 9px;margin:3px 3px 3px 0;background:#335;color:#eee;border:1px solid #557;border-radius:4px;cursor:pointer}
 button.a:hover{background:#447}
 input[type=number]{width:60px;background:#222;color:#eee;border:1px solid #555;border-radius:3px;padding:3px}
 label{margin-right:8px;white-space:nowrap}
 .row{display:flex;align-items:center;gap:6px;margin:3px 0}
 .row .n{width:84px;color:#bbb;font-size:13px}
 .row input[type=range]{flex:1;min-width:0}
 .row output{width:46px;text-align:right;font:12px monospace}
 #sw button{width:28px;height:28px;border-radius:50%;border:3px solid #333;margin-right:6px;cursor:pointer}
 #sw button.on{border-color:#fff}
 #huebar{height:8px;border-radius:3px;margin:6px 0 2px;background:linear-gradient(to right,#f00,#ff0,#0f0,#0ff,#00f,#f0f,#f00);opacity:.8}
 #log{height:120px;overflow:auto;background:#000;border:1px solid #333;padding:6px;font:12px monospace;white-space:pre-wrap}
 #snip{display:none;width:100%;height:190px;background:#000;color:#9f9;border:1px solid #333;font:11px monospace;box-sizing:border-box}
 .ok{color:#6e6}.bad{color:#f66}.dim{color:#999;font-size:13px}
 #status{font:12px monospace;white-space:pre}
</style></head><body>
<div id="left">
 <div id="bar"><div class="tabs" id="tabs"></div>
  <label id="bgl"><input type="checkbox" id="bg"> show image behind masks</label></div>
 <div id="wrap"><img id="view" alt="stream"><canvas id="ov"></canvas></div>
 <div class="dim" id="hint" style="margin-top:6px"></div>
</div>
<div id="right">
 <details open><summary>HSV thresholds</summary>
  <div id="sw" style="margin:8px 0"></div>
  <div class="dim">OpenCV units: H 0-179, S 0-255, V 0-255. Applied live; saved when you release a slider. % on each mask tile = share of pixels matched.</div>
  <div id="huebar"></div>
  <div id="hsvbox"></div>
  <button class="a" onclick="resetColour()">Reset this colour</button>
  <button class="a" onclick="showSnippet()">Python snippet</button>
  <textarea id="snip" readonly onclick="this.select()"></textarea>
  <div style="margin-top:8px"><label><input type="checkbox" id="cpick"> Colour picker</label>
   patch <input type="number" id="cpick_n" value="5" min="1" max="41" step="2"> px</div>
  <div class="dim">Tick it, then click the picture on any tab (on Masks, any tile). Shows the pixel's RGB / HSV and which colours
   it already counts as. Each click is kept as a sample; the buttons below change the colour picked above to cover
   all samples (plus H 3, S/V 15 either side).</div>
  <div id="pickout" style="font:12px monospace;white-space:pre-wrap;margin:4px 0"></div>
  <button class="a" onclick="pickApply('set')">Set colour to samples</button>
  <button class="a" onclick="pickApply('widen')">Widen colour to samples</button><br>
  <button class="a" onclick="pickClear(true)">Undo sample</button>
  <button class="a" onclick="pickClear(false)">Clear samples</button>
 </details>
 <details open><summary>Camera: white balance, exposure &amp; focus</summary>
  <div class="dim">Tip: leave auto on until the image looks right, then untick - it freezes at the current values.
   Focus is in dioptres = 1000 / distance in mm (12.5 = 80 mm, the mirror's image; 0 = infinity). Camera Module 3 only.</div>
  <div class="row"><label><input type="checkbox" id="ae"> Auto exposure</label>
   <label><input type="checkbox" id="awb"> Auto white balance</label>
   <label><input type="checkbox" id="af"> Autofocus</label></div>
  <div id="cambox"></div>
 </details>
 <details open><summary>Heading (IMU yaw) &amp; robot centre</summary>
  <div class="dim">Align on = the frame is rotated by the robot's yaw so it always faces the same way as the field (goal boxes stay axis-aligned).
   Yaw comes from the BNO08x; the slider below is only used when the IMU can't be read.</div>
  <label><input type="checkbox" id="yaw_en"> Align to field</label>
  <label><input type="checkbox" id="yaw_inv"> Invert yaw</label>
  <div class="row"><span class="n">Manual yaw</span><input type="range" id="yaw_man" min="-180" max="180" step="1"><output id="yaw_o"></output></div>
  <button class="a" onclick="post('/api/heading/zero')">Current heading = forward</button><br>
  <div class="dim">Check the sign: turn the robot by hand. In the Detect tab the field should stay still while the green arrow (robot front) turns. If the field spins instead, tick Invert, then press 'Current heading = forward' again.</div>
  <div class="row"><span class="n">Camera turn</span><select id="rot">
   <option value="NONE">0 (none)</option><option value="90_CLOCKWISE">90 clockwise</option>
   <option value="90_COUNTERCLOCKWISE">90 counterclockwise</option><option value="180">180</option></select></div>
  <div class="dim">Turns the picture so the robot's front points up in the Detect tab. Raw, Undistorted and Top-down are not turned.</div>
  <button class="a" onclick="pickRobotCentre()">Set robot centre (click Top-down)</button>
  <button class="a" onclick="post('/api/robot',{reset:true})">Reset centre</button>
 </details>
 <details open><summary>Ignore mask &amp; mirror crop</summary>
  <div class="dim">Paint over everything the robot must never detect: the mirror mount bars and our own body (leave
   the front clear, so a ball in the dribbler is still seen). Paints on the <b>Raw</b> tab, red = ignored, saved when
   you let go. Ignored pixels show dark red in the Masks / Detect tabs.</div>
  <label><input type="checkbox" id="paint"> Brush on</label>
  <label><input type="radio" name="pm" id="pm_paint" checked> paint</label>
  <label><input type="radio" name="pm" id="pm_erase"> erase</label>
  <div class="row"><span class="n">Brush px</span><input type="range" id="brush" min="2" max="80" step="1" value="14"><output id="brush_o"></output></div>
  <button class="a" onclick="clearMask()">Clear mask</button>
  <div class="dim" style="margin-top:6px">Mirror crop: only the inside of the cyan circle (Raw tab) is used, so nothing
   past the mirror's rim - the ceiling, the mount - is ever looked at. Fit it just inside the mirror's edge.</div>
  <label><input type="checkbox" id="crop_en"> Crop to the mirror</label>
  <div id="cropbox"></div>
  <button class="a" onclick="cropCentre()">Centre on robot centre</button>
 </details>
 <details open><summary>Distance calibration (no undistortion)</summary>
  <div class="dim">Instead of flattening the fisheye: measure how far out (pixels) the ball looks at known distances and fit a
   curve. Every pixel's direction is its angle from the robot centre, its distance comes from the curve.<br>
   1. Set the robot centre on the <b>Raw</b> tab (button above, click the middle of the robot).<br>
   2. Put the ball at a measured distance from the robot centre (centre to centre), type it, press Add point.
   Do 8-12 distances from close (~15 cm) to as far as you need (~100 cm), in different directions.<br>
   3. Fit. Yellow rings on the Raw tab show 20, 40, 60... cm; check the ball sits on the right ring.</div>
  <div class="row"><span class="n">Camera height cm</span><input type="number" id="rad_h" min="5" max="60" step="0.5" style="width:80px">
   <span class="dim">lens to floor</span></div>
  <div class="row"><span class="n">Distance cm</span><input type="number" id="rad_cm" min="0" max="300" step="0.5" style="width:80px">
   <button class="a" onclick="post('/api/radial/add',{cm:+$('rad_cm').value,cam_h:+$('rad_h').value})">Add point</button></div>
  <button class="a" onclick="post('/api/radial/undo')">Undo</button>
  <button class="a" onclick="post('/api/radial/reset')">Reset</button>
  <button class="a" onclick="post('/api/radial/fit')">Fit</button>
 </details>
 <details open><summary>Export for the robot script</summary>
  <div class="dim">Bundles the HSV ranges, exposure/white balance, lens calibration, top-down mapping, ignore mask, mirror crop and heading settings into one file the robot script loads with vision.py.</div>
  <button class="a" onclick="exportCfg()">Generate config file</button>
  <a id="dl" href="/api/export/download" style="color:#9cf;display:none">Download robot_vision_config.json</a>
 </details>
 <details><summary>Undistorted view (crop vs keep edges)</summary>
  <div class="dim">Balance 1 keeps the whole lens view (black borders), 0 crops to the clean centre and loses the edges. Zoom out shrinks it further.
   Only changes the Undistorted tab - the top-down view is built straight from the raw fisheye image, so it never loses edges to this.</div>
  <div class="row"><span class="n">Balance</span><input type="range" id="u_balance" min="0" max="1" step="0.05"><output id="uo_balance"></output></div>
  <div class="row"><span class="n">Zoom out</span><input type="range" id="u_fov_scale" min="1" max="4" step="0.1"><output id="uo_fov_scale"></output></div>
 </details>
 <details><summary>Lens calibration</summary>
  <div class="dim">Checkerboard INNER corners (= squares - 1 in each direction). Hold it at many positions/tilts, esp. frame edges. Use the Calibrate tab.</div>
  <label>cols <input id="cols" type="number" value="7" min="3"></label>
  <label>rows <input id="rows" type="number" value="6" min="3"></label><br>
  <button class="a" onclick="calAdd()">Capture (Space)</button>
  <button class="a" onclick="post('/api/cal/undo')">Undo</button>
  <button class="a" onclick="post('/api/cal/reset')">Reset</button><br>
  <button class="a" onclick="post('/api/cal/run')">Run calibration</button>
 </details>
 <details><summary>Top-down setup</summary>
  <div class="dim">Put a rectangle of known size on the floor (needs the lens calibrated first). Freeze a RAW fisheye snapshot, then click its corners: TL, TR, BR, BL (as seen in the image, far edge on top). It will look curved - just click the corners.</div>
  <button class="a" onclick="freeze()">Freeze &amp; pick points</button>
  <button class="a" onclick="clearPts()">Clear points</button><br>
  <label>width cm <input id="w_cm" type="number" value="60"></label>
  <label>height cm <input id="h_cm" type="number" value="40"></label><br>
  <label>px/cm <input id="ppc" type="number" value="2" step="0.5"></label>
  <label>margin cm <input id="margin" type="number" value="40"></label><br>
  <button class="a" onclick="applyTd()">Apply &amp; save</button>
  <button class="a" onclick="post('/api/td/clear')">Remove top-down</button>
 </details>
 <details open><summary>Live</summary><div id="status">...</div></details>
 <div id="log"></div>
</div>
<script>
const MODES=[['masks','Masks'],['detect','Detect'],['raw','Raw'],['calib','Calibrate'],['undistorted','Undistorted'],['topdown','Top-down']];
const HINTS={
 masks:'Annotated frame (top-left) + one mask per colour. Tune the HSV sliders on the right and watch the masks change.',
 detect:'Final frame after the camera turn (and yaw alignment if on) with goal detection - what the robot code sees. Green cross = robot centre, green arrow = robot front.',
 raw:'Raw camera frame (not rotated). Red = painted ignore mask, cyan circle = mirror crop. Tick Brush on (Ignore mask panel) to paint here.',
 calib:'Live checkerboard detection. Coloured corners = detected; press Capture.',
 undistorted:'Fisheye-corrected frame (not rotated). Straight lines should look straight. Use the balance / zoom-out sliders to keep the edges.',
 topdown:'Bird\'s-eye view (before the camera turn), built directly from the raw fisheye image. Green cross = robot centre.'};
const SWATCH={blue:'#38f',yellow:'#fd2',white:'#fff',green:'#3b3',orange:'#f80',orange_far:'#f50'};
const CH=[['H',0,179],['S',0,255],['V',0,255]];
const CAMS=[['exposure_us','Exposure µs',100,33000,100,'ae'],['analogue_gain','Gain',1,16,0.1,'ae'],
            ['red_gain','Red gain',0.5,8,0.05,'awb'],['blue_gain','Blue gain',0.5,8,0.05,'awb'],
            ['lens_position','Focus dpt',0,15,0.1,'af']];
const $=id=>document.getElementById(id);
const JH={'Content-Type':'application/json'};
let mode='masks',picking=false,robotPick=false,points=[],cfg=null,cur='blue',colourPick=false,pickPts=[];
const view=$('view'),ov=$('ov'),wrap=$('wrap');
 
// ---------- tabs / stream ----------
MODES.forEach(([m,t])=>{const b=document.createElement('button');b.textContent=t;b.id='tab_'+m;b.onclick=()=>setMode(m);$('tabs').appendChild(b)});
function setMode(m){
  mode=m;picking=false;robotPick=false;points=[];wrap.classList.toggle('pick',colourPick);
  wrap.classList.toggle('paint',painting&&m==='raw');
  MODES.forEach(([k])=>$('tab_'+k).classList.toggle('on',k===m));
  $('hint').textContent=HINTS[m];
  $('bgl').style.display=m==='masks'?'':'none';
  view.src='/stream?mode='+m+'&cols='+$('cols').value+'&rows='+$('rows').value+'&bg='+($('bg').checked?1:0)+'&t='+Date.now();
  draw()}
$('bg').onchange=()=>setMode('masks');
 
// ---------- logging / posting ----------
function log(msg,ok){const d=$('log');const s=document.createElement('div');s.className=ok===true?'ok':ok===false?'bad':'';s.textContent=msg;d.appendChild(s);d.scrollTop=d.scrollHeight}
async function post(path,body){
  const r=await fetch(path,{method:'POST',headers:JH,body:JSON.stringify(body||{})});
  const j=await r.json();if(j.msg)log(j.msg,j.ok);return j}
// throttled sender: merges rapid slider moves, always sends the latest; save=true sends immediately
function sender(path,ms){
  let pend={},t=null;
  return (p,save)=>{Object.assign(pend,p);
    const go=()=>{t=null;const b={...pend,save};pend={};
      return fetch(path,{method:'POST',headers:JH,body:JSON.stringify(b)})};
    if(save){clearTimeout(t);return go()}
    if(!t)t=setTimeout(go,ms)}}
const sendYaw=sender('/api/heading',80), sendUnd=sender('/api/undistort',80), sendCrop=sender('/api/crop',80);
 
// ---------- HSV sliders ----------
function buildColours(){
  COLOURS_.forEach(n=>{const b=document.createElement('button');b.style.background=SWATCH[n];b.title=n;b.id='sw_'+n;b.onclick=()=>selectColour(n);$('sw').appendChild(b)})}
function buildHsv(){
  const box=$('hsvbox');box.innerHTML='';
  CH.forEach(([n,mn,mx],i)=>['lo','hi'].forEach(k=>{
    const row=document.createElement('div');row.className='row';
    row.innerHTML=`<span class="n">${n} ${k==='lo'?'min':'max'}</span><input type="range" min="${mn}" max="${mx}" id="s_${k}_${i}"><output id="o_${k}_${i}"></output>`;
    box.appendChild(row);
    const s=row.querySelector('input');
    s.oninput=()=>hsvInput(k,i,+s.value,false);
    s.onchange=()=>hsvInput(k,i,+s.value,true)}))}
function refreshHsv(){
  const c=cfg.hsv[cur];
  CH.forEach((_,i)=>['lo','hi'].forEach(k=>{$('s_'+k+'_'+i).value=c[k][i];$('o_'+k+'_'+i).textContent=c[k][i]}))}
function selectColour(n){
  cur=n;COLOURS_.forEach(c=>$('sw_'+c).classList.toggle('on',c===n));refreshHsv()}
function hsvInput(k,i,v,save){
  const c=cfg.hsv[cur];c[k][i]=v;
  if(c.lo[i]>c.hi[i]){if(k==='lo')c.hi[i]=v;else c.lo[i]=v}
  refreshHsv();sendHsv(save)}
let hsvTimer=null;
function sendHsv(save){
  const go=()=>{hsvTimer=null;const c=cfg.hsv[cur];
    fetch('/api/hsv',{method:'POST',headers:JH,body:JSON.stringify({name:cur,lo:c.lo,hi:c.hi,save})})};
  if(save){clearTimeout(hsvTimer);go()}else if(!hsvTimer){hsvTimer=setTimeout(go,80)}}
async function resetColour(){
  const j=await post('/api/hsv/reset',{name:cur});
  if(j.hsv){cfg.hsv[cur]=j.hsv;refreshHsv()}}
async function showSnippet(){
  const t=await (await fetch('/api/snippet')).text();
  const a=$('snip');a.value=t;a.style.display='block';a.select()}
 
// ---------- colour picker ----------
$('cpick').onchange=()=>{colourPick=$('cpick').checked;wrap.classList.toggle('pick',colourPick)};
const rngTxt=r=>`H ${r.lo[0]}-${r.hi[0]}  S ${r.lo[1]}-${r.hi[1]}  V ${r.lo[2]}-${r.hi[2]}`;
async function pickAt(x,y){
  const j=await post('/api/pick',{mode,x,y,size:+$('cpick_n').value});
  if(!j.ok)return;
  pickPts.push([mode,x,y]);draw();
  const out=$('pickout');out.textContent='';
  const sw=document.createElement('span');
  sw.style.cssText=`display:inline-block;width:14px;height:14px;vertical-align:middle;border:1px solid #888;margin-right:6px;background:rgb(${j.rgb.join(',')})`;
  out.appendChild(sw);
  const share=Object.entries(j.share).map(([k,v])=>k+' '+v+'%').join(', ')||'none';
  out.appendChild(document.createTextNode(
    `RGB ${j.rgb.join(', ')}   HSV ${j.hsv.join(', ')}\n`+
    `counts as: ${j.inside.join(', ')||'nothing'}\n`+
    `patch ${j.patch_px.join('x')}: ${rngTxt(j.patch)}\n  matched: ${share}\n`+
    `${j.n} sample${j.n>1?'s':''} (${j.pixels} px) -> ${rngTxt(j.range)}`+(j.note?'\n'+j.note:'')))}
async function pickApply(how){
  const j=await post('/api/pick/apply',{name:cur,how});
  if(j.hsv){cfg.hsv[cur]=j.hsv;refreshHsv()}}
async function pickClear(undo){
  const j=await post(undo?'/api/pick/undo':'/api/pick/clear');
  if(undo)pickPts.pop();else pickPts=[];
  $('pickout').textContent=j.n?j.n+' samples kept':'';draw()}

// ---------- camera sliders ----------
function buildCam(){
  const box=$('cambox');
  CAMS.forEach(([k,lab,mn,mx,st])=>{
    const row=document.createElement('div');row.className='row';
    row.innerHTML=`<span class="n">${lab}</span><input type="range" id="c_${k}" min="${mn}" max="${mx}" step="${st}"><output id="co_${k}"></output>`;
    box.appendChild(row);
    const s=row.querySelector('input');
    s.oninput=()=>{cfg.camera[k]=+s.value;fmtCam(k);camSend({[k]:+s.value},false)};
    s.onchange=()=>camSend({[k]:+s.value},true)});
  $('ae').onchange=()=>camSend({ae:$('ae').checked},true);
  $('awb').onchange=()=>camSend({awb:$('awb').checked},true);
  $('af').onchange=()=>camSend({af:$('af').checked},true)}
const focusMm=d=>d>0?Math.round(1000/d)+' mm':'inf';
function fmtCam(k){const v=cfg.camera[k];$('co_'+k).textContent=k==='exposure_us'?Math.round(v):
  k==='lens_position'?(+v).toFixed(1)+' ('+focusMm(+v)+')':(+v).toFixed(2)}
function refreshCam(){
  const c=cfg.camera;$('ae').checked=c.ae;$('awb').checked=c.awb;$('af').checked=c.af;
  CAMS.forEach(([k,,,,,auto])=>{$('c_'+k).value=c[k];$('c_'+k).disabled=c[auto];fmtCam(k)})}
let camPending={},camTimer=null;
async function camSend(p,save){
  Object.assign(camPending,p);
  const go=async()=>{camTimer=null;const body={...camPending,save};camPending={};
    const j=await (await fetch('/api/camera',{method:'POST',headers:JH,body:JSON.stringify(body)})).json();
    if(j.msg&&!j.ok)log(j.msg,false);
    // only re-sync the sliders after a toggle, otherwise they'd fight the user's finger
    if(j.camera&&('ae' in body||'awb' in body||'af' in body)){cfg.camera=j.camera;refreshCam()}};
  if(save){clearTimeout(camTimer);return go()}else if(!camTimer){camTimer=setTimeout(go,100)}}
 
// ---------- heading / robot centre / undistort view ----------
function refreshYaw(){
  const y=cfg.yaw;$('yaw_en').checked=y.enabled;$('yaw_inv').checked=y.invert;
  $('yaw_man').value=y.manual;$('yaw_o').textContent=Math.round(y.manual)}
$('rot').onchange=()=>post('/api/rotation',{rotation:$('rot').value});
$('yaw_en').onchange=()=>sendYaw({enabled:$('yaw_en').checked},true);
$('yaw_inv').onchange=()=>sendYaw({invert:$('yaw_inv').checked},true);
$('yaw_man').oninput=()=>{$('yaw_o').textContent=$('yaw_man').value;sendYaw({manual:+$('yaw_man').value},false)};
$('yaw_man').onchange=()=>sendYaw({manual:+$('yaw_man').value},true);
function pickRobotCentre(){
  setMode('topdown');robotPick=true;wrap.classList.add('pick');
  $('hint').textContent='Click the robot centre in the top-down image (the point you want goal positions measured from, and the point the yaw rotation pivots on).'}
['balance','fov_scale'].forEach(k=>{
  const s=$('u_'+k);
  s.oninput=()=>{$('uo_'+k).textContent=(+s.value).toFixed(2);sendUnd({[k]:+s.value},false)};
  s.onchange=()=>sendUnd({[k]:+s.value},true)});
async function exportCfg(){const j=await post('/api/export');if(j.ok)$('dl').style.display='inline'}
// ---------- ignore mask (painted on the Raw tab, raw frame pixels) + mirror crop ----------
const maskCv=document.createElement('canvas');   // paint layer at camera resolution: red, alpha = ignored
let painting=false,stroke=false,lastPt=null,cursorPt=null;
async function loadMask(){
  maskCv.width=cfg.capture[0];maskCv.height=cfg.capture[1];
  const c=maskCv.getContext('2d');c.clearRect(0,0,maskCv.width,maskCv.height);
  if(cfg.has_mask){const im=new Image();im.src='/api/mask.png?t='+Date.now();await im.decode();c.drawImage(im,0,0)}
  draw()}
function viewXY(e){const r=view.getBoundingClientRect();
  return [(e.clientX-r.left)/r.width*view.naturalWidth,(e.clientY-r.top)/r.height*view.naturalHeight]}
function dab(p){
  const c=maskCv.getContext('2d'),b=+$('brush').value;
  c.globalCompositeOperation=$('pm_erase').checked?'destination-out':'source-over';
  c.fillStyle=c.strokeStyle='#f00';c.lineWidth=b;c.lineCap='round';
  if(lastPt){c.beginPath();c.moveTo(lastPt[0],lastPt[1]);c.lineTo(p[0],p[1]);c.stroke()}
  c.beginPath();c.arc(p[0],p[1],b/2,0,7);c.fill();lastPt=p}
function paintOn(){return painting&&mode==='raw'}
$('paint').onchange=()=>{painting=$('paint').checked;if(painting&&mode!=='raw')setMode('raw');
  wrap.classList.toggle('paint',paintOn());draw()};
$('brush').oninput=()=>{$('brush_o').textContent=$('brush').value;draw()};
wrap.addEventListener('pointerdown',e=>{if(!paintOn())return;e.preventDefault();wrap.setPointerCapture(e.pointerId);
  stroke=true;lastPt=null;cursorPt=viewXY(e);dab(cursorPt);draw()});
wrap.addEventListener('pointermove',e=>{if(!paintOn())return;cursorPt=viewXY(e);if(stroke)dab(cursorPt);draw()});
wrap.addEventListener('pointerleave',()=>{cursorPt=null;draw()});
const endStroke=()=>{if(!stroke)return;stroke=false;lastPt=null;
  post('/api/mask',{png:maskCv.toDataURL('image/png')}).then(j=>{if(j.ok)cfg.has_mask=j.share>0})};
wrap.addEventListener('pointerup',endStroke);wrap.addEventListener('pointercancel',endStroke);
async function clearMask(){maskCv.getContext('2d').clearRect(0,0,maskCv.width,maskCv.height);
  await post('/api/mask',{clear:true});cfg.has_mask=false;draw()}
const CROP=[['cx','Centre x',0],['cy','Centre y',1],['r','Radius',2]];
function buildCrop(){
  CROP.forEach(([k,lab,i])=>{
    const mx=i<2?cfg.capture[i]:Math.max(...cfg.capture);
    const row=document.createElement('div');row.className='row';
    row.innerHTML=`<span class="n">${lab} px</span><input type="range" id="k_${k}" min="${i<2?0:5}" max="${mx}" step="1"><output id="ko_${k}"></output>`;
    $('cropbox').appendChild(row);
    const s=row.querySelector('input');
    s.oninput=()=>{cfg.crop[k]=+s.value;$('ko_'+k).textContent=s.value;sendCrop({[k]:+s.value},false);draw()};
    s.onchange=()=>sendCrop({[k]:+s.value},true)});
  $('crop_en').onchange=()=>{cfg.crop.enabled=$('crop_en').checked;sendCrop({enabled:cfg.crop.enabled},true);
    if(cfg.crop.enabled&&mode!=='raw')setMode('raw');draw()}}
function refreshCrop(){$('crop_en').checked=cfg.crop.enabled;
  CROP.forEach(([k])=>{$('k_'+k).value=cfg.crop[k];$('ko_'+k).textContent=Math.round(cfg.crop[k])})}
async function cropCentre(){const j=await post('/api/crop',{centre:true,save:true});if(j.crop){cfg.crop=j.crop;refreshCrop();draw()}}
function refreshUnd(){['balance','fov_scale'].forEach(k=>{$('u_'+k).value=cfg.undistort[k];$('uo_'+k).textContent=(+cfg.undistort[k]).toFixed(2)})}
 
// ---------- calibration / top-down ----------
async function calAdd(){await post('/api/cal/add',{cols:+$('cols').value,rows:+$('rows').value})}
async function freeze(){
  const j=await post('/api/td/snapshot');if(!j.ok)return;
  picking=true;points=[];wrap.classList.add('pick');
  $('hint').textContent='Frozen raw frame. Click the 4 corners: TL, TR, BR, BL. Then Apply & save.';
  view.src='/snapshot.jpg?t='+Date.now()}
function clearPts(){points=[];draw()}
async function applyTd(){
  if(points.length!==4){log('Pick 4 points first.',false);return}
  const j=await post('/api/td/apply',{points,w_cm:+$('w_cm').value,h_cm:+$('h_cm').value,px_per_cm:+$('ppc').value,margin_cm:+$('margin').value});
  if(j.ok)setMode('topdown')}
wrap.addEventListener('click',e=>{
  if(paintOn())return;
  const r=view.getBoundingClientRect();
  const x=(e.clientX-r.left)/r.width*view.naturalWidth,y=(e.clientY-r.top)/r.height*view.naturalHeight;
  if(robotPick){robotPick=false;wrap.classList.toggle('pick',colourPick);$('hint').textContent=HINTS[mode];post('/api/robot',{x,y});return}
  if(colourPick&&!picking){pickAt(x,y);return}
  if(!picking||points.length>=4)return;
  points.push([x,y]);draw()});
function draw(){
  const w=view.clientWidth,h=view.clientHeight;ov.width=w;ov.height=h;
  const c=ov.getContext('2d');c.clearRect(0,0,w,h);
  if(!view.naturalWidth)return;
  const sx=w/view.naturalWidth,sy=h/view.naturalHeight;
  if(mode==='raw'&&cfg&&!picking){        // ignore mask (red) + mirror crop (cyan circle, outside dimmed)
    c.globalAlpha=0.45;c.drawImage(maskCv,0,0,w,h);c.globalAlpha=1;
    const k=cfg.crop;
    if(k&&k.enabled){
      c.fillStyle='rgba(0,0,0,0.55)';c.beginPath();c.rect(0,0,w,h);c.ellipse(k.cx*sx,k.cy*sy,k.r*sx,k.r*sy,0,0,7);c.fill('evenodd');
      c.strokeStyle='#0ff';c.lineWidth=1.5;c.beginPath();c.ellipse(k.cx*sx,k.cy*sy,k.r*sx,k.r*sy,0,0,7);c.stroke()}
    if(paintOn()&&cursorPt){const b=+$('brush').value/2;
      c.strokeStyle=$('pm_erase').checked?'#0f0':'#fff';c.lineWidth=1;
      c.beginPath();c.ellipse(cursorPt[0]*sx,cursorPt[1]*sy,b*sx,b*sy,0,0,7);c.stroke()}}
  if(!picking)pickPts.forEach(([m,x,y],i)=>{if(m!==mode)return;
    c.strokeStyle=i===pickPts.length-1?'#fff':'#ff0';c.lineWidth=1.5;c.beginPath();c.arc(x*sx,y*sy,5,0,7);c.stroke()});
  if(!picking)return;
  c.strokeStyle='#f80';c.fillStyle='#f33';c.lineWidth=1.5;c.font='bold 14px sans-serif';
  c.beginPath();points.forEach(([x,y],i)=>i?c.lineTo(x*sx,y*sy):c.moveTo(x*sx,y*sy));
  if(points.length===4)c.closePath();c.stroke();
  points.forEach(([x,y],i)=>{c.beginPath();c.arc(x*sx,y*sy,4,0,7);c.fill();c.fillText(['TL','TR','BR','BL'][i],x*sx+7,y*sy-6)})}
view.addEventListener('load',draw);window.addEventListener('resize',draw);
document.addEventListener('keydown',e=>{
  if(e.code==='Space'&&mode==='calib'&&e.target.tagName!=='INPUT'){e.preventDefault();calAdd()}});
$('cols').onchange=$('rows').onchange=()=>{if(mode==='calib')setMode('calib')};
 
// ---------- live status ----------
async function poll(){
  try{
    const s=await (await fetch('/api/status')).json();
    const m=s.meta||{},f=(v,d)=>v==null?'-':(+v).toFixed(d),y=s.yaw||{};
    $('status').textContent=
     `fps: ${s.fps.toFixed(1)}   frame: ${s.size[0]}x${s.size[1]}   final: ${s.canvas?s.canvas.join('x'):'-'}\n`+
     `camera now: exp ${f(m.exposure_us,0)}us  gain ${f(m.analogue_gain,2)}\n`+
     `            R ${f(m.red_gain,2)}  B ${f(m.blue_gain,2)}  focus ${m.lens_position==null?'-':f(m.lens_position,2)+' dpt ('+focusMm(+m.lens_position)+')'}\n`+
     `yaw: raw ${f(y.raw,1)} (${y.source||'-'})  -> ${f(y.effective,1)} deg  align ${y.enabled?'ON':'off'}\n`+
     `imu: ${(s.imu||{}).state||'-'} ${(s.imu||{}).msg||''}\n`+
     `lens calibrated: ${s.calibrated}${s.rms!=null?'  (RMS '+s.rms.toFixed(3)+')':''}\n`+
     `calib frames:    ${s.cal_frames}\n`+
     `top-down:        ${s.topdown?s.topdown.size[0]+'x'+s.topdown.size[1]+' @ '+s.topdown.px_per_cm+' px/cm':'not set'}\n`+
     `robot centre:    ${s.robot?s.robot.map(v=>v.toFixed(0)):'image centre'}\n`+
     `goalpos:         ${s.goalpos.map(v=>v.toFixed(1))}\n`+
     `own goal:        ${s.own_goalpos.map(v=>v.toFixed(1))}`;
  }catch(e){}
  setTimeout(poll,500)}
 
let COLOURS_=[];
(async()=>{
  cfg=await (await fetch('/api/settings')).json();
  COLOURS_=cfg.colours;
  buildColours();buildHsv();buildCam();selectColour('blue');refreshCam();refreshYaw();refreshUnd();buildCrop();$('rot').value=cfg.rotation;refreshCrop();
  $('brush_o').textContent=$('brush').value;
  setMode('masks');loadMask();poll()})();
</script></body></html>
"""
 
 
def get_view(mode, cols, rows, show_bg):
    with S.lock:
        fid = S.fid
        raw, und, td = S.raw, S.undist, S.topdown
        final, det, masks, unseen = S.final, S.detect_img, S.masks, S.unseen
        saved = len(S.obj)
    if raw is None:
        return fid, None
    if mode == "raw":
        img = radial_rings(raw.copy(), _raw_centre(raw))
    elif mode == "calib":
        img = raw.copy()
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        found, corners = find_board(gray, cols, rows, fast=True)
        if found:
            cv2.drawChessboardCorners(img, (cols, rows), corners, found)
        cv2.putText(img, f"saved: {saved}  {'BOARD OK' if found else 'no board'}", (6, 16),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, (0, 255, 0) if found else (0, 0, 255), 1)
    elif mode == "undistorted":
        img = und if und is not None else label(raw, "NOT CALIBRATED YET")
    elif mode == "topdown":
        if td is not None:
            img = td.copy()
            x, y = robot_base_point(img.shape, CFG.robot)
            cv2.drawMarker(img, (int(x), int(y)), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(img, "robot", (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 255, 0), 1)
        elif und is not None:
            img = label(und, "TOP-DOWN NOT SET (showing undistorted)")
        else:
            img = label(raw, "NOT CALIBRATED YET")
    elif mode == "masks":
        img = None if masks is None else build_montage(final, det, masks, show_bg, unseen)
    else:
        img = det
    return fid, img
 
 
def jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None
 
 
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
 
    def log_message(self, *a):
        pass
 
    def send_bytes(self, data, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
 
    def send_json(self, obj, code=200):
        self.send_bytes(json.dumps(obj).encode(), "application/json", code)
 
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/":
                self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/stream":
                mode = q.get("mode", ["masks"])[0]
                cols = int(q.get("cols", ["7"])[0])
                rows = int(q.get("rows", ["6"])[0])
                show_bg = q.get("bg", ["0"])[0] == "1"
                self.stream(mode, cols, rows, show_bg)
            elif u.path == "/snapshot.jpg":
                with S.lock:
                    snap = S.snapshot
                if snap is None:
                    self.send_bytes(b"no snapshot", "text/plain", 404)
                else:
                    self.send_bytes(jpeg(snap), "image/jpeg")
            elif u.path == "/api/status":
                self.send_json(self.status())
            elif u.path == "/api/settings":
                with CFG.lock:
                    self.send_json({"hsv": CFG.hsv, "camera": CFG.camera, "undistort": CFG.undistort,
                                    "yaw": CFG.yaw, "robot": CFG.robot, "crop": CFG.crop, "rotation": CFG.rotation,
                                    "has_mask": CFG.mask is not None, "capture": list(CAPTURE_SIZE),
                                    "colours": COLOURS})
            elif u.path == "/api/export/download":
                if os.path.exists(EXPORT_FILE):
                    with open(EXPORT_FILE, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Disposition", 'attachment; filename="robot_vision_config.json"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_bytes(b"nothing generated yet", "text/plain", 404)
            elif u.path == "/api/mask.png":
                self.send_bytes(mask_png(), "image/png")
            elif u.path == "/api/snippet":
                self.send_bytes(python_snippet().encode(), "text/plain; charset=utf-8")
            else:
                self.send_bytes(b"not found", "text/plain", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
 
    def stream(self, mode, cols, rows, show_bg):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        last = -1
        while True:
            fid, img = get_view(mode, cols, rows, show_bg)
            if img is None or fid == last:
                time.sleep(0.01)
                continue
            last = fid
            data = jpeg(img)
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                             + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
 
    def status(self):
        td = P.topdown
        with S.lock:
            return {
                "fps": S.fps,
                "size": list(CAPTURE_SIZE),
                "canvas": S.canvas,
                "calibrated": P.K is not None,
                "rms": S.rms,
                "cal_frames": len(S.obj),
                "topdown": None if td is None else {"size": list(td[2]), "px_per_cm": td[3]},
                "robot": CFG.robot,
                "goalpos": S.goalpos or [0, 0],
                "own_goalpos": S.own_goalpos or [0, 0],
                "meta": S.meta,
                "yaw": S.yaw_info,
                "imu": dict(IMU_STATE),
            }
 
    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            path = urlparse(self.path).path
 
            if path == "/api/cal/add":
                res = cal_add(int(body.get("cols", 7)), int(body.get("rows", 6)))
            elif path == "/api/cal/undo":
                with S.lock:
                    if S.obj:
                        S.obj.pop()
                        S.img.pop()
                    res = {"ok": True, "msg": f"{len(S.obj)} frames saved."}
            elif path == "/api/cal/reset":
                with S.lock:
                    S.obj, S.img, S.board = [], [], None
                res = {"ok": True, "msg": "Calibration frames cleared."}
            elif path == "/api/cal/run":
                res = cal_run()
            elif path == "/api/td/snapshot":
                with S.lock:
                    if P.K is None or S.raw is None:
                        res = {"ok": False, "msg": "Calibrate the lens first - the top-down view is built from the lens model."}
                    else:
                        S.snapshot = S.raw.copy()
                        res = {"ok": True, "msg": "Raw snapshot frozen."}
            elif path == "/api/td/apply":
                res = td_apply(body)
            elif path == "/api/td/clear":
                P.clear_topdown()
                res = {"ok": True, "msg": "Top-down removed."}
            elif path == "/api/hsv":
                res = api_hsv(body)
            elif path == "/api/hsv/reset":
                res = api_hsv_reset(body)
            elif path == "/api/pick":
                res = api_pick(body)
            elif path == "/api/pick/apply":
                res = api_pick_apply(body)
            elif path == "/api/pick/undo":
                res = api_pick_clear(True)
            elif path == "/api/pick/clear":
                res = api_pick_clear(False)
            elif path == "/api/camera":
                res = api_camera(body)
            elif path == "/api/undistort":
                res = api_undistort(body)
            elif path == "/api/heading":
                res = api_heading(body)
            elif path == "/api/heading/zero":
                res = api_heading_zero()
            elif path == "/api/export":
                res = api_export()
            elif path == "/api/rotation":
                res = api_rotation(body)
            elif path == "/api/robot":
                res = api_robot(body)
            elif path == "/api/radial/add":
                res = api_radial_add(body)
            elif path == "/api/radial/undo":
                res = api_radial_undo()
            elif path == "/api/radial/reset":
                res = api_radial_reset()
            elif path == "/api/radial/fit":
                res = api_radial_fit()
            elif path == "/api/mask":
                res = api_mask(body)
            elif path == "/api/crop":
                res = api_crop(body)
            else:
                return self.send_json({"ok": False, "msg": "unknown endpoint"}, 404)
            self.send_json(res)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self.send_json({"ok": False, "msg": f"Server error: {e!r}"}, 500)
 
 
def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostname()
 
 
def main():
    global CAM
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000, help="web UI port")
    ap.add_argument("--no-imu", action="store_true", help="don't read the IMU (use the manual yaw slider)")
    ap.add_argument("--imu-addr", type=lambda v: int(v, 0), default=0x4A, help="BNO08x I2C address (0x4A or 0x4B)")
    ap.add_argument("--imu-bitbang", default="", metavar="SCL,SDA",
                    help="use bit-banged I2C on these board pins, e.g. D6,D5 (default: hardware I2C)")
    ap.add_argument("--imu-report", choices=["game", "rotation"], default="game",
                    help="game = no magnetometer (default), rotation = with magnetometer")
    args = ap.parse_args()
 
    if args.no_imu:
        IMU_STATE.update(state="off", msg="disabled with --no-imu")
    else:
        threading.Thread(target=imu_loop, args=(args.imu_addr, args.imu_bitbang, args.imu_report), daemon=True).start()
 
    CAM = make_camera()
    threading.Thread(target=capture_loop, args=(CAM,), daemon=True).start()
    while S.raw is None:
        time.sleep(0.05)
 
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    print(f"Capturing at {CAPTURE_SIZE}.  lens calibrated: {P.K is not None}  "
          f"top-down: {P.topdown is not None}")
    time.sleep(0.5)
    print(f"IMU: {IMU_STATE['state']} {IMU_STATE['msg']}")
    print(f"Open  http://{local_ip()}:{args.port}   (or tunnel: ssh -L {args.port}:localhost:{args.port} <user>@<pi-ip>)")
    print("Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
        CAM.stop()
 
 
if __name__ == "__main__":
    main()