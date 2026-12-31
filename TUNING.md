# Settings that are worth changing

Grouped by when you change them. The line numbers (second column) move when a file is changed, so search for the name (Ctrl+F).
Every setting has a comment in the code that says what it does. The words `TUNE` in the code mark the ones that must be tried on the real robot.

**After a change, test it on the PC first:**
- `python simulator.py` = one game in a window. `python sim_int.py` = on the international field.
- `python evaluate.py --a "vector" --b "vector strategy.BASELINE_SPD=0.8" --opps v4 --max 16` = 16 games with the setting as it is and 16 with the new value. It
  changes the setting only for the test, not in the file.

## Before every match

All in `robot_config.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `ENEMY_DETECTION` | 40 | `False` | `True` = the robot sees other robots. `False` when their robots look like the carpet. While it is `False` the robot never marks, shoves, pushes back or drives round opponents. |
| `GOAL_SWITCH_CLOSED` | 19 | `"yellow"` | The goal that we attack when the goal switch is closed. Change it to `"blue"` if the robots go for the wrong goal. |
| `GOAL_FROM_CAMERA` | 20 | `False` | `True` = don't use the switch: attack the goal that is in front of the robot at the start. |
| `REF_MODULE` | 15 | `False` | `True` = the RCJ comms module is on the switch pin. `False` = our own on/off switch. |
| `NO_DRIBBLER_STRATEGY` | 106 | `True` | `True` = the striker plays `strategy_nodribbler.py`. `False` = it plays the normal striker (it needs the dribbler). |

## At a new place, or on a new carpet

**First redo the colours** with `python3 test_camera.py`. It saves `robot_vision_config.json`. Every robot needs its own one: never copy it to the other robot. The size of the field is in `field.py` and `field_int.py`.

All in `robot_config.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `LDR_LINE_THRESHOLD` | 57 | `1500` | A line sensor reading below this is a white line. Check it with `python3 test_parts.py colour` on the carpet and on the line. |
| `LED_BRIGHTNESS_START` | 60 | `40000` | Brightness of the LEDs under the robot at the start (0 to 65535). While paused the robot adjusts it itself. |
| `CAPTURE_ZONE` | 35 | `(-5.0, 5.0, ROBOT_RADIUS - 3.0, ROBOT_RADIUS + 4.0)` | The box in front of the robot where the ball counts as in the dribbler: left, right, back, front (cm). `test_localisation.py` draws it. |

## For each robot

All in `robot_config.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `DRIVE_MOTORS` | 99-104 | 4 motors | The four wheel motors of the striker, with the numbers from `python3 test_parts.py motor`. `DefenseRobot` has its own. |
| `DRIBBLER` | 105 | `None` | The dribbler motor of the striker. `None` = it has none. |
| `DRIBBLER` | 121 | a motor | The dribbler motor of the goalie. **These numbers are copied from the striker: calibrate before you use it.** |
| `DRIBBLER_SPEED` | 107 | `200000000` | Speed of the dribbler. Put a minus in front if it spins the ball away. |
| `HAS_KICKER` | 108 | `True` | `False` = this robot has no kicker. |
| `COLOUR_PCB_ADDRESS`, `IR_PCB_ADDRESS`, `KICK_COMMAND` | 48, 51, 53 | see there | Addresses of the two sensor boards, and the command that fires the solenoid. Must be the same as in the boards' program. |
| `KICK_PULSE`, `KICK_COOLDOWN` | 109 | `0.05`, `1.0` | How long the kicker gets power (change it in small steps!), and the shortest time between two kicks, in seconds. |
| `ROBOT_ID` | 98 | `1` | 1 for the striker, 2 for the goalie. They must be different. |
| `ODOM_CM_PER_UNIT`, `ENCODER_SIGN` | 85 | see there | How far the robot drives per motor speed unit, and `-1` when the wheels turn the wrong way. Measure with `python3 test_parts.py odometry`. |
| `ROBOT_RADIUS` | 33 | `11.0` | From the middle of the robot to its outside (cm). Nearly every file uses it. |

## Driving

All in `robot_config.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `BASE_SPEED` | 70 | `80000000` | Full speed. The other speeds are parts of it. |
| `TURN_MAX`, `TURN_FULL_ERR` | 73 | `0.6`, `1.0` | Fastest turning (part of full speed), and from how many radians off it is used. |
| `DRIBBLE_SPEED_MIN` | 79 | `0.38` | With the ball: fastest driving sideways and backwards. Too high = it loses the ball. |
| `DRIBBLE_TURN_MAX`, `DRIBBLE_MAX_ACCEL` | 78 | `0.4`, `10.0` | With the ball: fastest turning, and how quickly the wheels may change speed. |
| `DRIVE_ANGLE_OFFSET` | 75 | `-90` | Degrees that the drive direction is turned. Change it when the robot drives in a wrong direction. |

## Driving: stopping

All in `motion.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `BRAKE_SMOOTH`, `BRAKE_LEAD` | 8 | `0.5`, `12.0` | How quickly it changes direction, and how many cm it still rolls before slowing down works. |
| `PARK_ENTER`, `PARK_RESUME` | 11 | `2.0`, `5.0` | It stops this close to its target, and starts again when it is further away than the second number (cm). |

## The white line

All in `robot_config.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `LINE_TOUCH_SAFETY` | 43 | `6.0` | This many cm of the robot must stay over the line. Bigger = more careful. |
| `PRECISE_STD` | 45 | `6.0` | When the position is less unsure than this (cm), it decides if we are out. Otherwise the line sensors do. |

## The white line: slowing down

All in `world.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `SLOW_START`, `SLOW_STOP` | 37 | `20.0`, `2.0` | It begins to slow down this far before the limit, and stands still this close to it (cm). |
| `LDR_VECTOR_IS_ESCAPE` | 28 | `True` | Change it when the robot drives **out** at the line instead of back in. |
| `SPEED_MULTI` | 42 | `{0: 1, 1: 0.6, 2: 0.5, 3: 0.3, 4: 0.1}` | Slower after touching the line 1, 2, 3 or 4 times within 3 seconds. |

# Strategy

`strategy.py` is the RCJA field and `strategy_int.py` the international one. They share nothing: a setting that has the same name in both files must be changed in both.
There are no on / off switches for moves: a move is a state in `choose_state()`, and without its two lines there it is off.

## RCJA goalie

All in `strategy.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `GUARD_RADIUS` | 78 | `25` | How far in front of our goal it stands (cm). |
| `HOLD_DIST`, `HOLD_OUT` | 85 | `100.0`, `30.0` | It stands between ball and goal while the ball is closer to our goal than the first number, at most as far out as the second (cm). |
| `CHALLENGE_DIST` | 108 | `70.0` | An opponent with the ball closer to our goal than this is tackled (cm). |
| `DANGER_DIST` | 110 | `35.0` | A ball in our penalty area closer to the goalie than this is taken (cm). |
| `GOALIE_MAX_OUT` | 112 | `12.0` | How far in front of our penalty area it may go to the ball (cm). |
| `PRESSED_GAP`, `CLEAR_PATH` | 126 | `45.0`, `60.0` | With the ball: an opponent this close makes it hurry, and this much of the way must be free for a kick (cm). |

## RCJA striker

All in `strategy.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `CHASE_SLOW_DIST`, `CHASE_SLOW_SPEED` | 450 | `25.0`, `0.6` | Closer to the ball than this (cm) it slows down to this speed. Too fast = the ball bounces off. |
| `ORBIT_DIST` | 919 | `25` | How far away it goes round the ball (cm). |
| `JUKE_X`, `JUKE_Y` | 474 | `27.0`, `42.0` | The juke: how far beside the middle it goes up, and how far up the field (cm). |
| `JUKE_CROSS_UP` | 479 | `0.58` | How much it still goes up while it drives across. |
| `JUKE_SHOT` | 498 | `0.0` | Room a shot must have (cm). Bigger = fewer, better shots. |
| `KICK_V` | 1204 | `250.0` | How fast a kick makes the ball (cm/s). Measure it with `measure_physics.py`. |
| `SHOVE_POWER` | 465 | `1.5` | How strong it pushes back (1 = `BASE_SPEED`). |

## International goalie

All in `strategy_int.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `GUARD_COVER`, `GUARD_MAX_OUT` | 88 | `0.6`, `36.0` | How far it comes out: this part of the ball's distance, and at most this far (cm). |
| `HOLD_DIST`, `HOLD_OUT` | 100 | `100.0`, `30.0` | The ball is closer to our goal than the first number: it stands in its way, at most as far out as the second (cm). |
| `CHALLENGE_DIST` | 120 | `50.0` | An opponent with the ball closer to our goal than this is tackled (cm). |
| `TAKE_ZONE`, `TAKE_MARGIN` | 124 | `70.0`, `15.0` | It takes a free ball up to this far in front of our goal, when it is this much closer to it than everyone else (cm). |
| `PUSH_CALL_IN`, `PUSH_CALL_BELOW` | 152 | `22.0`, `19.0` | Where it waits beside the neutral spot after a pushing call (cm). |

## International striker

All in `strategy_int.py`. The chase, the juke and the shot have the same settings as in `strategy.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `JUKE_Y` | 568 | `57.0` | The juke: how far up the field it goes first (cm). |
| `SIDE_UNTIL_Y`, `SIDE_SPEED` | 549 | `40.0`, `0.6` | Got the ball near a side line: up along the line to here (cm), at this speed. |
| `EDGE_SPEED` | 541 | `0.6` | Speed for picking up a ball at the edge. |
| `MARK_GAP` | 516 | `-3.0` | Gap to the opponent that hides the ball (cm). Negative = it leans on it. |
| `BOX_POKE` | 60 | `6.0` | How much of the robot always sticks out of a penalty area (cm). |
| `WALL_STOP` | 1038 | `0.13` | It brakes when it would be at a wall in this many seconds. |

The play when the robot doesn't know where it is: `strategy_fallback.py`.

## Camera: speed

All in `robot_config.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `VISION_MAX_FPS` | 24 | `120` | Most pictures per second. The real number is on the pages `test_drive.py` and `test_localisation.py`. When the lights flicker in the picture, try 100. |
| `VISION_WORKERS`, `VISION_CV_THREADS` | 26 | `2`, `2` | Pictures worked on at the same time, and helpers for each. Too many slow the Pi down. |

## Camera: what counts

All in `vision.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `BALL_MIN_AREA`, `GOAL_MIN_AREA`, `FIELD_MIN_AREA` | 60 | `2.0`, `15.0`, `600.0` | Smallest patch that counts as ball, goal, or "I can see the field" (square cm). |
| `FAR_BALL_CM` | 62 | `45.0` | Further away than this the second orange range (`orange_far`) also counts as ball (cm). |
| `LINE_MAX_RANGE` | 80 | `120.0` | Lines further away than this are not used (cm). |
| `OBSTACLE_MIN_SIZE`, `OBSTACLE_MAX_RANGE` | 84 | `12.0`, `82.0` | Smallest and furthest thing that counts as a robot (cm). |
| `WHITE_BODY_KERNEL` | 100 | `12.0` | White things thicker than this are robots, not lines (cm). |

How long the robot remembers a ball that it doesn't see: `BALL_LOST_TIME` = `0.3` s (`world.py`, 988). How long it drives on without a new picture:
`CAMERA_BLIND` = `0.3` s (`common.py`, 26).

## Wiring and messages (hardly ever)

All in `robot_config.py`.

| Setting | Line | Now | What it does |
| --- | --- | --- | --- |
| `SWITCH_PIN`, `GOAL_SWITCH_PIN` | 14 | `25`, `26` | Pins of the on/off switch and of the goal switch. |
| `TEAM_ID`, `COMMS_PORT` | 10 | `"GERM_INC"`, `5555` | Must be the same on both robots, and different from other teams. |
| `IR_ON_PCB` | 67 | `True` | `False` = ignore the infrared sensors: for a match against robots whose lidars or ToF sensors send out infrared light. The line sensors and the kicker still work. |
