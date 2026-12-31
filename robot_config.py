"""Every setting of the robots in one place: the shared settings first, then what differs between the two robots
(motors, dribbler, kicker) at the end.

Directions: seen from the robot, x = to the right and y = ahead. On the field, y = towards the goal we attack. The
compass is in radians: 0 = facing that goal, turning left makes it bigger."""
import math
from collections import namedtuple

# ---- Wi-Fi between the two robots (comms.py)
TEAM_ID = "GERM_INC"        # messages from robots with another team name are ignored
COMMS_PORT = 5555           # both robots must use the same one

# ---- switches
SWITCH_PIN = 25                # GPIO pin of the on/off switch or of the comms module
REF_MODULE = False             # True = RCJ comms module (3.3 V = play), False = our own on/off switch (closed = paused)
ZERO_MAX_ERR = 0.17            # radians: facing this close to the goal at the start of a pause counts as facing it
GOAL_SWITCH_PIN = 26           # GPIO pin of the switch that says which goal we attack
# the goal we attack when it is closed. Swap to "blue" if the robots go for the wrong goal
GOAL_SWITCH_CLOSED = "yellow"
GOAL_FROM_CAMERA = False       # True = no goal switch: attack the goal that is in front of the robot at the start

# ---- camera (vision.py)
VISION_CONFIG = "robot_vision_config.json"  # the calibration that test_camera.py saves
VISION_MAX_FPS = 120        # pictures per second. The HQ camera can do 120 at 1332x990
VISION_CV_THREADS = 2       # OpenCV threads per vision worker
VISION_WORKERS = 2          # pictures worked on at the same time
VISION_PROCESSES = True     # True = each worker is its own process (uses more CPU cores)

# ---- main loop (common.py)
CONTROL_PERIOD = 0.01       # s per loop: 100 loops a second

# ---- sizes (cm)
ROBOT_RADIUS = 11.0         # from the centre to the outside
# the ball is in the dribbler when it is in this box: from left to right, from back to front
CAPTURE_ZONE = (-5.0, 5.0, ROBOT_RADIUS - 3.0, ROBOT_RADIUS + 4.0)
BALL_RADIUS = 2.1           # the ball
BALL_BLIND_RING = 2.0       # the camera does not see a ball that is this close to the robot

# ---- seeing the other robots
ENEMY_DETECTION = True     # TUNE before each match: False when their robots look like the carpet

# ---- the edge of the field
LINE_TOUCH_SAFETY = 6.0     # the robot's edge may go over the line until this much is left ...
MAX_OUT = ROBOT_RADIUS - LINE_TOUCH_SAFETY  # ... so its centre may be this far past the line's outer edge
PRECISE_STD = 6.0           # position less unsure than this: it decides about the line, not the LDRs

# ---- the two sensor boards (PCBs): their I2C addresses and commands. They must be the same as in the boards' program
COLOUR_PCB_ADDRESS = 0x64   # TUNE: `i2cdetect -y 1` shows which addresses answer
COLOUR_READ_COMMAND = 0x01  # "send me the line sensor readings"
BRIGHTNESS_COMMAND = 0x03   # "set the LEDs", followed by two bytes: 0 to 65535, the low byte first
IR_PCB_ADDRESS = 0x65       # TUNE: a guess
IR_READ_COMMAND = 0x02      # "send me the IR sensor readings"
KICK_COMMAND = 0x04         # TUNE: a guess. "fire the solenoid", followed by one byte: for how many milliseconds

# ---- line sensors (LDRs) under the robot, and their LEDs
LDR_COUNT = 32                 # number of LDRs
LDR_LINE_THRESHOLD = 1500      # TUNE on each new carpet: a reading below this = white line
LDR_START_ANGLE = math.pi / 2  # direction of the first one, seen from the robot (90 degrees = ahead)
LDR_RING_RADIUS = 5.0          # cm from the robot's centre to the LDRs
LED_BRIGHTNESS_START = 40000   # 0 to 65535. common.LedCalibrator changes it while paused

# ---- infrared sensors that see the ball
IR_COUNT = 12                 # number of IR sensors
IR_START_ANGLE = math.pi / 2  # direction of the first one
# False = ignore the IR sensors: for a match against robots whose lidars or ToF sensors send out infrared light.
# The line sensors and the kicker still work, and the ball then comes from the camera and the teammate only
IR_ON_PCB = True

# ---- driving (motion.py). Motor speeds are in units of the motor driver
BASE_SPEED = 80000000         # full speed
LINE_ESCAPE_SPEED = BASE_SPEED * 1.5  # speed for driving back in from a line
MOTOR_MAX = BASE_SPEED * 1.5  # no wheel ever turns faster
TURN_MAX = 0.6                # fastest turning, as a part of BASE_SPEED ...
TURN_FULL_ERR = 1.0           # ... used when it is this many radians off. Slower when it is less
DRIVE_ANGLE_OFFSET = -90      # TUNE: degrees the strategy's drive direction is turned before the wheels

# ---- driving with the ball
DRIBBLE_TURN_MAX = 0.4      # fastest turning, as a part of BASE_SPEED
DRIBBLE_SPEED_MIN = 0.38    # fastest driving sideways and backwards, as a part of the speed forwards
DRIBBLE_MAX_ACCEL = 10.0    # biggest change of a wheel's speed in a second, in BASE_SPEEDs

# ---- wheel encoders
WHEEL_ODOMETRY = True       # True = the wheel encoders tell the localisation how far the robot drove
# TUNE (python3 test_parts.py odometry): cm/s per motor speed unit
ODOM_CM_PER_UNIT = 200.0 / (math.sqrt(2) * BASE_SPEED)
ENCODER_SIGN = 1            # TUNE: -1 if test_parts.py odometry shows the wheels turning the wrong way
ODOM_READ_EVERY = 2         # motor loops (5 ms each) per reading


# ==================================== the two robots ====================================
# What differs between the striker and the goalie. The classes are only used as named boxes of settings:
# the main files pass one of them on (as "hw"), and the code reads e.g. hw.ROBOT_ID or hw.HAS_KICKER.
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
    HAS_KICKER = True            # False = no solenoid on the IR board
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
    HAS_KICKER = True
    KICK_PULSE = 0.05
    KICK_COOLDOWN = 1.0
