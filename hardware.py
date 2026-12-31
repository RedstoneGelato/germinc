"""Everything that talks to the electronics, one thread each: compass (IMU), colour PCB, IR PCB, motors, kicker.
Only runs on the Pi. hw below = robot_config.AttackRobot or robot_config.DefenseRobot."""
import math
import threading
import time

import adafruit_bno08x
import board
import busio
from adafruit_bno08x.i2c import BNO08X_I2C
from smbus2 import SMBus, i2c_msg
from steelbar_powerful_bldc_driver import PowerfulBLDCDriver

import robot_config as cfg
from utils import HeadingFilter, wrap_pi
from world import Odometry


# ======== The compass
class IMUThread(threading.Thread):
    """The compass (BNO085): reads the heading about 100 times a second. compass() gives it: 0 = towards the goal we
    attack, turning left makes it bigger (radians)."""

    def __init__(self):
        super().__init__()
        self.daemon = True
        self.running = True

        self.i2c = busio.I2C(board.SCL, board.SDA)
        self._open()

        self.heading = 0
        self.heading_offset = 0
        self.filter = HeadingFilter()
        self.ready = False

    def _open(self):
        """Starts the sensor."""
        self.imu = BNO08X_I2C(self.i2c)
        self.imu.enable_feature(adafruit_bno08x.BNO_REPORT_GAME_ROTATION_VECTOR)

    def run(self):
        """Reads the heading. After 20 errors in a row it starts the sensor again."""
        errors = 0
        while self.running:
            try:
                quat = self.imu.game_quaternion
                errors = 0
            except Exception as e:
                quat = None
                errors += 1
                if errors == 1:
                    print(f"IMU read error: {e!r}")
                if errors % 20 == 0:
                    try:
                        self._open()
                        self.filter.reanchor()
                        print("IMU re-opened")
                    except Exception as e2:
                        print(f"IMU re-open failed: {e2!r}")
            if quat is not None:
                self.ready = True

                x, y, z, w = quat

                self.heading = self.filter.update(math.atan2(
                    2*(w*z + x*y),
                    1 - 2*(y*y + z*z)
                ), time.monotonic())
            time.sleep(0.01)

    def continue_from(self, compass):
        """After a restart of the program: the robot faces this way now."""
        self.heading_offset = 0
        self.filter.continue_from(compass)

    def zero(self, facing=0.0):
        """The robot faces this way now (0 = towards the goal we attack)."""
        self.heading_offset = self.heading - facing

    def compass(self):
        """The heading, from -pi to pi."""
        return wrap_pi(self.heading - self.heading_offset)


# ======== The two sensor boards
I2C_BUS = 1
REPLY_DELAY = 0.02          # seconds a board needs between our question and its answer
TRIES = 3                   # how often we try to reach a board ...
RETRY_DELAY = 0.02          # ... and the seconds between the tries
STALE_AFTER_ERRORS = 5      # errors in a row after which the old readings are dropped
CARPET_READING = 4095       # the line sensor reading we use when the board does not answer: no line


class SensorPCB(threading.Thread):
    """What both sensor boards have in common: a thread that asks the board for its readings again and again.

    snapshot() gives the newest readings, one per sensor."""

    def __init__(self, name, address, read_command, sensor_count, no_answer):
        super().__init__()
        self.daemon = True
        self.running = True
        self.ready = False              # True = the board answered the last question

        self.name = name
        self.address = address
        self.read_command = read_command
        self.sensor_count = sensor_count
        self.no_answer = no_answer      # what snapshot() gives when the board does not answer
        self.readings = no_answer
        self.bus = SMBus(I2C_BUS)
        self.lock = threading.Lock()    # one message at a time: a kick must not get in between
        self.interrupted = False        # True = a kick was sent after our question

    def read(self):
        """Asks the board for its readings. Tries it TRIES times. Each reading comes as two bytes, the low one first."""
        problem = None
        for _ in range(TRIES):
            try:
                with self.lock:
                    self.interrupted = False
                    self.bus.write_byte(self.address, self.read_command)
                time.sleep(REPLY_DELAY)
                answer = i2c_msg.read(self.address, self.sensor_count * 2)
                with self.lock:
                    self.bus.i2c_rdwr(answer)
                    interrupted = self.interrupted
                if not interrupted:
                    data = bytes(answer)
                    return [data[2*i] | (data[2*i + 1] << 8) for i in range(self.sensor_count)]
            except OSError as e:
                problem = e
                time.sleep(RETRY_DELAY)
        raise IOError(f"no answer: {problem}")

    def write(self, command, data):
        """Sends a command with some bytes. Tries it TRIES times. True = the board took it."""
        for _ in range(TRIES):
            try:
                with self.lock:
                    self.interrupted = True
                    self.bus.write_i2c_block_data(self.address, command, data)
                return True
            except OSError:
                time.sleep(RETRY_DELAY)
        return False

    def update(self):
        """One loop of the thread."""
        self.readings = self.read()

    def run(self):
        """Reads the sensors again and again."""
        errors = 0
        while self.running:
            try:
                self.update()
                self.ready = True
                if errors >= STALE_AFTER_ERRORS:
                    print(f"{self.name} PCB answers again")
                errors = 0
            except Exception as e:
                self.ready = False
                errors += 1
                if errors == 1 or errors % 500 == 0:
                    print(f"{self.name} PCB I2C error ({errors} in a row): {e!r}")
                if errors == STALE_AFTER_ERRORS:
                    self.readings = self.no_answer
            time.sleep(0.02)

        self.bus.close()

    def snapshot(self):
        """The newest readings."""
        return self.readings


class ColourPCBThread(SensorPCB):
    """The colour board under the robot: the LDRs (line sensors, low = white) and the brightness of the LEDs."""

    def __init__(self):
        super().__init__("Colour", cfg.COLOUR_PCB_ADDRESS, cfg.COLOUR_READ_COMMAND, cfg.LDR_COUNT,
                         [CARPET_READING] * cfg.LDR_COUNT)
        self.brightness_target = 0
        self._brightness_sent = None

    def set_brightness(self, value: float):
        """Brightness of the LEDs, 0 to 65535. The thread sends it."""
        self.brightness_target = int(max(0.0, min(65535.0, value)))

    def update(self):
        """One loop of the thread: sends the brightness when it changed, then reads the LDRs."""
        target = self.brightness_target
        if target != self._brightness_sent and self.write(cfg.BRIGHTNESS_COMMAND, [target & 0xFF, target >> 8]):
            self._brightness_sent = target
        super().update()


class IRPCBThread(SensorPCB):
    """The IR board: the infrared sensors that see the ball, and the solenoid.

    snapshot() is None when the board does not answer, or when IR_ON_PCB is False. The solenoid works either way."""

    def __init__(self):
        super().__init__("IR", cfg.IR_PCB_ADDRESS, cfg.IR_READ_COMMAND, cfg.IR_COUNT, None)

    def update(self):
        """One loop of the thread."""
        if cfg.IR_ON_PCB:
            super().update()

    def fire(self, pulse):
        """Fires the solenoid for pulse seconds. The board gets the time in milliseconds and has to switch
        off by itself."""
        if not self.write(cfg.KICK_COMMAND, [int(round(pulse * 1000))]):
            print("KICK FAILED: the IR PCB does not answer")


# ======== The motors
MOTOR_CURRENT_LIMIT = 262144   # highest motor current, in units of the motor driver
MOTOR_SPEED_LIMIT = 546133333  # highest motor speed, in units of the motor driver


class MotorThread(threading.Thread):
    """The four wheel motors and the dribbler. The others call set(), set_dribbler() and stop(). This thread sends the
    speeds to the motor drivers all the time, and reads how fast the wheels really turn."""

    def __init__(self, motors, dribbler=None, dribbler_speed=0):
        super().__init__()
        self.daemon = True
        self.running = True

        self.speedlimit = MOTOR_SPEED_LIMIT
        self.speeds = (0, 0, 0, 0)
        self.dribbler_speed = 0
        self.dribbler_on_speed = dribbler_speed

        self.i2c = busio.I2C(board.SCL, board.SDA)
        self.wheels = [self._make_driver(*m) for m in motors]
        self.drivers = list(self.wheels)
        self.dribbler = None
        self.has_dribbler = dribbler is not None
        if dribbler is not None:
            self.dribbler = self._make_driver(*dribbler)
            self.drivers.append(self.dribbler)
        self.odometry = Odometry()
        self.compass = None       # IMU heading function; set = the encoders are read into self.odometry
        self.measured = (0, 0, 0, 0)
        self._odom_errors = 0

    def _make_driver(self, addr, elec_offset, sincos_centre):
        """Sets up one motor driver. The numbers come from robot_config.py."""
        m = PowerfulBLDCDriver(self.i2c, addr)
        m.set_current_limit_foc(MOTOR_CURRENT_LIMIT)
        m.set_id_pid_constants(1500, 200)
        m.set_speed_pid_constants(4e-2, 4e-4, 3e-2)
        m.set_position_pid_constants(275, 0, 0)
        m.set_position_region_boundary(250000)
        m.set_ELECANGLEOFFSET(elec_offset)
        m.set_SINCOSCENTRE(sincos_centre)
        m.set_speed_limit(self.speedlimit)
        m.configure_operating_mode_and_sensor(3, 1)
        m.configure_command_mode(12)
        return m

    def run(self):
        """Sends the speeds about 200 times a second."""
        errors = 0
        loops = 0
        while self.running:
            try:
                for wheel, speed in zip(self.wheels, self.speeds):
                    wheel.set_speed(int(-speed))
                if self.dribbler is not None:
                    self.dribbler.set_speed(int(-self.dribbler_speed))
                errors = 0
            except Exception as e:
                errors += 1
                if errors == 1 or errors % 1000 == 0:
                    print(f"Motor I2C error ({errors} in a row): {e!r}")
            loops += 1
            if self.compass is not None and cfg.WHEEL_ODOMETRY and loops % cfg.ODOM_READ_EVERY == 0:
                self._read_encoders()
            time.sleep(0.005)

    def _read_encoders(self):
        """Reads how fast the wheels turn and gives it to self.odometry (world.Odometry)."""
        try:
            measured = []
            for wheel in self.wheels:
                wheel.update_quick_data_readout()
                speed = wheel.get_speed_QDR()
                if speed >= 1 << 31:        # the library reads the speed as unsigned
                    speed -= 1 << 32
                measured.append(-cfg.ENCODER_SIGN * speed)     # set_speed() is sent -speed
            self.measured = tuple(measured)
            self.odometry.add(time.monotonic(), self.measured, self.speeds, self.compass())
            self._odom_errors = 0
        except Exception as e:
            self._odom_errors += 1
            if self._odom_errors == 1 or self._odom_errors % 1000 == 0:
                print(f"Encoder read error ({self._odom_errors} in a row): {e!r}")

    def set(self, speeds):
        """The four wheel speeds: front-left, back-left, back-right, front-right."""
        self.speeds = tuple(speeds)

    def set_dribbler(self, on):
        self.dribbler_speed = self.dribbler_on_speed if on else 0

    def stop(self):
        self.set((0, 0, 0, 0))
        self.dribbler_speed = 0


# ======== The kicker
class Kicker:
    """The solenoid on the IR board. kick() powers it for pulse seconds, but not again before cooldown seconds are
    over."""

    def __init__(self, ir_pcb, pulse, cooldown):
        self.ir_pcb = ir_pcb
        self.pulse, self.cooldown = pulse, cooldown
        self.last = -1e9

    def ready(self):
        return time.monotonic() - self.last >= self.cooldown

    def kick(self):
        """Kicks. False when it was too soon."""
        if not self.ready():
            return False
        self.last = time.monotonic()
        # in the background, so that a board that does not answer never holds up the main loop
        threading.Thread(target=self.ir_pcb.fire, args=(self.pulse,), daemon=True).start()
        return True


def make_motors(hw):
    """The motors of this robot."""
    return MotorThread(hw.DRIVE_MOTORS, hw.DRIBBLER, hw.DRIBBLER_SPEED)


def make_kicker(hw, ir_pcb):
    """The kicker of this robot, or None when it has none."""
    return Kicker(ir_pcb, hw.KICK_PULSE, hw.KICK_COOLDOWN) if hw.HAS_KICKER else None
