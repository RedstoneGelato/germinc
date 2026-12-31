"""Every setting of the robots in one place: shared settings first, then the two robots' own (motors, kicker) at the end.
Frames: robot = +x right, +y forward; field = +y towards the goal we attack; compass = CCW radians, 0 = facing it."""
import math
from collections import namedtuple

TEAM_ID = "GERM_INC"
COMMS_PORT = 5555

SWITCH_PIN = 25
REF_MODULE = False          # True = RCJ comms module (3.3 V = play), False = our own on/off switch (closed = paused)
ZERO_MAX_ERR = 0.17
GOAL_SWITCH_PIN = 26
GOAL_SWITCH_CLOSED = "yellow"   # swap to "blue" if the robots go for the wrong goal
GOAL_FROM_CAMERA = False
KEEP_AWAY_SWITCH_PIN = None     # GPIO pin of a keep-away switch on the attack robot (closed = keep the ball instead of
                                # attacking, read every tick, needs the dribbler); None = no switch, keep_away.KEEP_AWAY

VISION_CONFIG = "robot_vision_config.json"
VISION_MAX_FPS = 120         # the HQ camera's 1332x990 mode tops out at 120 fps
VISION_CV_THREADS = 2        # OpenCV threads per vision worker
VISION_WORKERS = 2           # camera pictures analysed at the same time
VISION_PROCESSES = True      # True = each worker is its own process (uses more CPU cores)

CONTROL_PERIOD = 0.01

ROBOT_RADIUS = 11.0
CAPTURE_ZONE = (-5.0, 5.0, ROBOT_RADIUS - 3.0, ROBOT_RADIUS + 4.0)
BALL_RADIUS = 2.1
BALL_BLIND_RING = 2.0

ENEMY_DETECTION = True

LINE_TOUCH_SAFETY = 6.0
MAX_OUT = ROBOT_RADIUS - LINE_TOUCH_SAFETY
PRECISE_STD = 6.0

LDR_COUNT = 32
LDR_LINE_THRESHOLD = 1500  # TUNE on each new carpet: below this = white line
LDR_START_ANGLE = math.pi / 2
LDR_RING_RADIUS = 5.0       # cm from the robot centre: the LDRs sit on a 10 cm diameter ring under the middle of the robot
LED_BRIGHTNESS_START = 40000

IR_COUNT = 12
IR_START_ANGLE = math.pi / 2
IR_ON_PCB = True

BASE_SPEED = 80000000
LINE_ESCAPE_SPEED = BASE_SPEED * 1.5
MOTOR_MAX = BASE_SPEED * 1.5
TURN_MAX = 0.6
TURN_FULL_ERR = 1.0
DRIVE_ANGLE_OFFSET = 0       # the simulated wheels need no offset (on the real robot it is -90)
DRIBBLE_TURN_MAX = 0.4
DRIBBLE_SPEED_MIN = 0.38
DRIBBLE_MAX_ACCEL = 10.0

WHEEL_ODOMETRY = True        # True = the localisation moves the robot by the wheel encoders' measured speeds
ODOM_CM_PER_UNIT = 200.0 / (math.sqrt(2) * BASE_SPEED)   # TUNE (python3 test_parts.py odometry): cm/s per motor speed unit
ENCODER_SIGN = 1             # TUNE: -1 if test_parts.py odometry shows the wheels turning the wrong way
ODOM_READ_EVERY = 2          # motor loops (5 ms each) per encoder read


# ==================================== the two robots ====================================
# What differs between the striker and the goalie. The classes are only used as named boxes of settings:
# the main files pass one of them on (as "hw"), and the code reads e.g. hw.ROBOT_ID or hw.KICKER_PIN.
# One Motor per motor driver: its I2C address and the two calibration numbers `python3 test_parts.py motor` prints.
Motor = namedtuple("Motor", "i2c_address elec_angle_offset sincos_centre")


class AttackRobot:               # the striker (main_attack.py)
    ROBOT_ID = 1                 # comms id: must differ between the two robots
    DRIVE_MOTORS = [             # order: front-left, back-left, back-right, front-right (pushes at 45/135/225/315 deg)
        Motor(25, 1352943616, 1239),
        Motor(26, 1562013184, 1257),
        Motor(32, 1790344448, 1226),
        Motor(27, 1764227840, 1247),
    ]
    DRIBBLER = None   # None = no dribbler
    NO_DRIBBLER_STRATEGY = True  # True = main_attack.py plays strategy_nodribbler.py (push the ball, never hold it)
    DRIBBLER_SPEED = 200000000   # TUNE: flip the sign if it spins the ball away
    KICKER_PIN = 17              # GPIO pin of the solenoid, None = no kicker
    KICK_PULSE = 0.05            # TUNE carefully: seconds the solenoid is powered
    KICK_COOLDOWN = 1.0          # seconds between kicks


class DefenseRobot:              # the goalie (main_defence.py)
    ROBOT_ID = 2
    DRIVE_MOTORS = [
        Motor(26, 1168928512, 1240),
        Motor(32, 1226029824, 1257),
        Motor(28, 1317619456, 1236),
        Motor(25, 1392997120, 1225),
    ]
    DRIBBLER = Motor(27, 1431223552, 1245)   # TUNE: placeholder copied from the striker - calibrate before use
    DRIBBLER_SPEED = 200000000
    KICKER_PIN = 17              # TUNE: check the pin on this robot (python3 test_parts.py solenoid)
    KICK_PULSE = 0.05
    KICK_COOLDOWN = 1.0
