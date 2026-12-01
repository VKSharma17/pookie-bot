"""
KinBot / PookieBot Hardware Abstraction Layer (HAL)
===================================================
Provides 100% plug-and-play Sim-to-Real parity.
Code written against BaseRobotBridge operates identically in:
  1. 'sim'  mode (MuJoCo 4.0 3D physics digital twin)
  2. 'real' mode (Physical OpenBot chassis via USB-OTG/Bluetooth serial)
"""

import math
import time
import threading
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Tuple


class BaseRobotBridge(ABC):
    """Abstract interface defining all motor, safety, and sensor interactions."""

    def __init__(self, safety_stop_dist_m: float = 0.20):
        self._lock = threading.RLock()
        self.safety_dist = safety_stop_dist_m
        self.cmd_left_pwm = 0.0
        self.cmd_right_pwm = 0.0
        self.obstacle_stop_active = False
        self.user_stop_active = False
        self.abort_event = threading.Event()
        self.latest_sonar_dist_m = 10.0
        self.battery_voltage = 7.4
        self.active_skill = "IDLE"
        self.last_vlm_latency_ms = 0
        self.last_tx_packet = "c0,0"
        self.last_rx_packet = "s1000.0cm"

    @abstractmethod
    def send_motors(self, left_pwm: float, right_pwm: float):
        """Send target motor PWM values in range [-255, 255]."""
        pass

    @abstractmethod
    def stop(self):
        """Instant emergency/active dynamic stop."""
        pass

    @abstractmethod
    def step(self) -> float:
        """Perform one control update step and return sonar distance in meters."""
        pass

    def request_stop(self):
        """Preemptively abort any active control loop and halt motors."""
        with self._lock:
            self.abort_event.set()
            self.user_stop_active = True
            self.active_skill = "USER_STOP"
        self.stop()

    def clear_abort(self):
        """Clear user abort latch before starting a new explicit skill."""
        with self._lock:
            self.abort_event.clear()
            self.user_stop_active = False

    def set_active_skill(self, skill: str, vlm_latency_ms: Optional[int] = None):
        """Update active skill and optional VLM latency for telemetry HUD."""
        with self._lock:
            self.active_skill = skill
            if vlm_latency_ms is not None:
                self.last_vlm_latency_ms = int(vlm_latency_ms)

    def get_sonar_distance(self) -> float:
        """Return the most recent obstacle distance in meters."""
        with self._lock:
            return self.latest_sonar_dist_m

    def is_safety_stop_active(self) -> bool:
        """Return True if hardware safety cutoff is currently engaged."""
        with self._lock:
            return self.obstacle_stop_active

    def is_abort_requested(self) -> bool:
        """Return True if an external stop/abort was requested."""
        return self.abort_event.is_set()

    def get_hal_state(self) -> str:
        """Return concise HAL safety state badge string."""
        with self._lock:
            if self.obstacle_stop_active:
                return "<20cm E-STOP"
            if self.user_stop_active or self.abort_event.is_set():
                return "USER STOP"
            return "SAFE"

    def get_pose(self) -> Tuple[float, float, float]:
        """Return (x, y, yaw_rad) in world/odometry frame."""
        return (0.0, 0.0, 0.0)

    def get_telemetry(self) -> Dict[str, Any]:
        """Return a snapshot of current telemetry data."""
        x, y, yaw = self.get_pose()
        with self._lock:
            return {
                "cmd_left": round(self.cmd_left_pwm, 1),
                "cmd_right": round(self.cmd_right_pwm, 1),
                "sonar_m": round(self.latest_sonar_dist_m, 3),
                "sonar_cm": round(self.latest_sonar_dist_m * 100.0, 1),
                "safety_stop": self.obstacle_stop_active,
                "user_stop": self.user_stop_active,
                "hal_state": self.get_hal_state(),
                "tx_packet": self.last_tx_packet,
                "rx_packet": self.last_rx_packet,
                "active_skill": self.active_skill,
                "vlm_latency_ms": self.last_vlm_latency_ms,
                "battery_v": self.battery_voltage,
                "pose": [round(x, 3), round(y, 3), round(yaw, 3)],
            }


class SimRobotBridge(BaseRobotBridge):
    """
    Simulation implementation of BaseRobotBridge using MuJoCo physics.
    Controls actuators and reads rangefinder sensor directly from MjModel & MjData.
    """

    def __init__(
        self,
        model,
        data,
        max_speed_rad_s: float = 12.0,
        safety_stop_dist_m: float = 0.20,
        sim_lock: Optional[threading.RLock] = None,
    ):
        super().__init__(safety_stop_dist_m=safety_stop_dist_m)
        import mujoco
        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.max_speed = max_speed_rad_s
        self.sim_lock = sim_lock or threading.RLock()

        # Look up actuator and sensor IDs
        self.sensor_sonar_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "ultrasonic_sonar")
        self.act_fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fl")
        self.act_rl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_rl")
        self.act_fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fr")
        self.act_rr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_rr")
        self.body_robot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pookiebot")
        self.dynamic_obstacle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dynamic_obstacle")

        # Smooth velocity ramping states
        self.cur_left = 0.0
        self.cur_right = 0.0

    def send_motors(self, left_pwm: float, right_pwm: float):
        """Clamp and store desired motor PWM."""
        with self._lock:
            self.cmd_left_pwm = max(-255.0, min(255.0, float(left_pwm)))
            self.cmd_right_pwm = max(-255.0, min(255.0, float(right_pwm)))

    def stop(self):
        """Zero out commanded velocities."""
        with self._lock:
            self.cmd_left_pwm = 0.0
            self.cmd_right_pwm = 0.0
            self.last_tx_packet = "c0,0"

    def step(self) -> float:
        """Read sensor, check safety threshold, and write actuator controls."""
        with self._sim_lock_ctx(), self._lock:
            # 1. Read ultrasonic sensor
            sonar_dist = 10.0
            if self.sensor_sonar_id != -1:
                sensor_adr = self.model.sensor_adr[self.sensor_sonar_id]
                val = float(self.data.sensordata[sensor_adr])
                if val > 0.02:
                    sonar_dist = val
                else:
                    sonar_dist = 10.0
            self.latest_sonar_dist_m = sonar_dist
            self.last_rx_packet = f"s{sonar_dist * 100.0:.1f}cm" if sonar_dist < 9.9 else "sCLEAR"

            # 2. Hardware-level obstacle fail-safe & user stop override
            is_moving_forward = (self.cmd_left_pwm > 0) or (self.cmd_right_pwm > 0)
            if self.abort_event.is_set() or self.user_stop_active:
                self.obstacle_stop_active = (sonar_dist <= self.safety_dist)
                target_left = 0.0
                target_right = 0.0
                eff_left_pwm = 0
                eff_right_pwm = 0
                ramp_rate = 2.4
            elif sonar_dist <= self.safety_dist and is_moving_forward:
                self.obstacle_stop_active = True
                target_left = 0.0
                target_right = 0.0
                eff_left_pwm = 0
                eff_right_pwm = 0
                ramp_rate = 2.4
            else:
                self.obstacle_stop_active = False
                target_left = (self.cmd_left_pwm / 255.0) * self.max_speed
                target_right = (self.cmd_right_pwm / 255.0) * self.max_speed
                eff_left_pwm = int(round(self.cmd_left_pwm))
                eff_right_pwm = int(round(self.cmd_right_pwm))
                ramp_rate = 2.0 if (target_left == 0.0 and target_right == 0.0) else 0.8

            self.last_tx_packet = f"c{eff_left_pwm},{eff_right_pwm}"

            # Smooth velocity ramping (prevents physical shock / tipping)
            self.cur_left += max(-ramp_rate, min(ramp_rate, target_left - self.cur_left))
            self.cur_right += max(-ramp_rate, min(ramp_rate, target_right - self.cur_right))

            # 3. Apply to wheel actuators
            self.data.ctrl[self.act_fl] = self.cur_left
            self.data.ctrl[self.act_rl] = self.cur_left
            self.data.ctrl[self.act_fr] = self.cur_right
            self.data.ctrl[self.act_rr] = self.cur_right

            return sonar_dist

    def _sim_lock_ctx(self):
        return self.sim_lock

    def spawn_obstacle_ahead(self, distance_m: float = 0.55) -> bool:
        """Teleport the dynamic_obstacle body directly in front of the robot."""
        if self.dynamic_obstacle_id == -1:
            return False
        with self.sim_lock:
            jnt_id = self.model.body_jntadr[self.dynamic_obstacle_id]
            if jnt_id == -1:
                return False
            qpos_adr = self.model.jnt_qposadr[jnt_id]
            dof_adr = self.model.jnt_dofadr[jnt_id]

            x, y, yaw = self.get_pose()
            ox = x + distance_m * math.cos(yaw)
            oy = y + distance_m * math.sin(yaw)

            self.data.qpos[qpos_adr : qpos_adr + 3] = [ox, oy, 0.14]
            self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[dof_adr : dof_adr + 6] = 0.0
            self.mujoco.mj_forward(self.model, self.data)
            return True

    def clear_obstacle(self) -> bool:
        """Move dynamic_obstacle back outside the room arena."""
        if self.dynamic_obstacle_id == -1:
            return False
        with self.sim_lock:
            jnt_id = self.model.body_jntadr[self.dynamic_obstacle_id]
            if jnt_id == -1:
                return False
            qpos_adr = self.model.jnt_qposadr[jnt_id]
            dof_adr = self.model.jnt_dofadr[jnt_id]
            self.data.qpos[qpos_adr : qpos_adr + 3] = [-8.0, -8.0, 0.14]
            self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[dof_adr : dof_adr + 6] = 0.0
            self.mujoco.mj_forward(self.model, self.data)
            return True

    def get_position(self):
        """Return 3D global position [x, y, z] of the robot body in simulation."""
        with self.sim_lock:
            return self.data.xpos[self.body_robot_id].copy()

    def get_pose(self) -> Tuple[float, float, float]:
        """Return 2D pose (x, y, yaw_rad) in simulation world frame."""
        with self.sim_lock:
            pos = self.data.xpos[self.body_robot_id]
            q = self.data.xquat[self.body_robot_id]
            qw, qx, qy, qz = q[0], q[1], q[2], q[3]
            siny_cosp = 2.0 * (qw * qz + qx * qy)
            cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            return (float(pos[0]), float(pos[1]), float(yaw))


class RealRobotBridge(BaseRobotBridge):
    """
    Physical hardware implementation of BaseRobotBridge.
    Communicates with Arduino Nano via USB-OTG Serial using OpenBot protocol (115200 baud).
    """

    def __init__(
        self,
        port: str = "COM3",
        baudrate: int = 115200,
        safety_stop_dist_m: float = 0.20,
        wheel_radius_m: float = 0.033,
        track_width_m: float = 0.15,
    ):
        super().__init__(safety_stop_dist_m=safety_stop_dist_m)
        self.port = port
        self.baudrate = baudrate
        self.wheel_radius_m = wheel_radius_m
        self.track_width_m = track_width_m
        self.serial_conn = None
        self.is_connected = False
        self._rx_thread = None
        self._running = False
        self._serial_lock = threading.Lock()

        # Dead-reckoning pose from wheel encoder RPM telemetry ('w<l>,<r>')
        self._pose_x = 0.0
        self._pose_y = 0.0
        self._pose_yaw = 0.0
        self._last_odom_ts = time.monotonic()

        self._connect_serial()

    def _connect_serial(self):
        """Attempt to open physical serial connection and wait for Nano DTR reset."""
        try:
            import serial
            self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=0.1)
            # Arduino Nano reboots on DTR toggle when serial port opens
            time.sleep(1.8)
            self.is_connected = True
            self._running = True
            self._rx_thread = threading.Thread(target=self._read_loop, daemon=True)
            self._rx_thread.start()
            print(f"[RealRobotBridge] Connected to physical Arduino on {self.port} at {self.baudrate} baud.")
        except Exception as e:
            print(f"[RealRobotBridge] Warning: Could not open {self.port} ({e}). Operating in dry-run mode.")
            self.is_connected = False

    def _write_serial(self, payload: str):
        if self.is_connected and self.serial_conn:
            with self._serial_lock:
                try:
                    self.serial_conn.write(payload.encode("ascii"))
                except Exception as e:
                    print(f"[RealRobotBridge] Serial write error: {e}")

    def _read_loop(self):
        """Background thread parsing incoming OpenBot telemetry strings."""
        while self._running and self.serial_conn and self.serial_conn.is_open:
            try:
                line = self.serial_conn.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                # 's<dist>' -> Sonar distance in cm
                if line.startswith("s"):
                    dist_cm = float(line[1:])
                    should_emergency_stop = False
                    with self._lock:
                        self.latest_sonar_dist_m = dist_cm / 100.0
                        self.last_rx_packet = f"s{dist_cm:.1f}cm"
                        if self.latest_sonar_dist_m <= self.safety_dist and (
                            self.cmd_left_pwm > 0 or self.cmd_right_pwm > 0
                        ):
                            self.obstacle_stop_active = True
                            self.cmd_left_pwm = 0.0
                            self.cmd_right_pwm = 0.0
                            self.last_tx_packet = "c0,0"
                            should_emergency_stop = True
                        else:
                            self.obstacle_stop_active = False
                    if should_emergency_stop:
                        self._write_serial("c0,0\n")

                # 'w<left_rpm>,<right_rpm>' -> Wheel encoder velocity dead-reckoning
                elif line.startswith("w"):
                    parts = line[1:].split(",")
                    if len(parts) == 2:
                        l_rpm, r_rpm = float(parts[0]), float(parts[1])
                        now = time.monotonic()
                        dt = max(0.0, min(0.5, now - self._last_odom_ts))
                        self._last_odom_ts = now
                        v_l = (l_rpm * 2.0 * math.pi / 60.0) * self.wheel_radius_m
                        v_r = (r_rpm * 2.0 * math.pi / 60.0) * self.wheel_radius_m
                        v = 0.5 * (v_l + v_r)
                        omega = (v_r - v_l) / self.track_width_m
                        with self._lock:
                            self._pose_yaw += omega * dt
                            self._pose_x += v * math.cos(self._pose_yaw) * dt
                            self._pose_y += v * math.sin(self._pose_yaw) * dt

                # 'v<volts>' -> Battery voltage
                elif line.startswith("v"):
                    with self._lock:
                        self.battery_voltage = float(line[1:])
            except Exception:
                pass

    def send_motors(self, left_pwm: float, right_pwm: float):
        """Format command as 'c<left>,<right>\\n' and write to serial."""
        with self._lock:
            self.cmd_left_pwm = max(-255.0, min(255.0, float(left_pwm)))
            self.cmd_right_pwm = max(-255.0, min(255.0, float(right_pwm)))

            if (self.abort_event.is_set() or self.user_stop_active) or (
                self.obstacle_stop_active and (self.cmd_left_pwm > 0 or self.cmd_right_pwm > 0)
            ):
                payload = "c0,0\n"
            else:
                payload = f"c{int(self.cmd_left_pwm)},{int(self.cmd_right_pwm)}\n"
            self.last_tx_packet = payload.strip()

        self._write_serial(payload)

    def stop(self):
        """Send immediate stop packet."""
        with self._lock:
            self.cmd_left_pwm = 0.0
            self.cmd_right_pwm = 0.0
            self.last_tx_packet = "c0,0"
        self._write_serial("c0,0\n")

    def step(self) -> float:
        """In real hardware, updates happen asynchronously in background thread."""
        with self._lock:
            return self.latest_sonar_dist_m

    def get_pose(self) -> Tuple[float, float, float]:
        """Return dead-reckoned 2D pose (x, y, yaw_rad) from wheel odometry."""
        with self._lock:
            return (self._pose_x, self._pose_y, self._pose_yaw)

    def close(self):
        """Clean shutdown."""
        self.stop()
        self._running = False
        with self._serial_lock:
            if self.serial_conn and self.serial_conn.is_open:
                self.serial_conn.close()


def get_robot_bridge(mode: str = "sim", **kwargs) -> BaseRobotBridge:
    """
    Factory function for seamless Sim-to-Real switching.
    Usage:
        bridge = get_robot_bridge(mode="sim", model=m, data=d)
        # or for real hardware:
        bridge = get_robot_bridge(mode="real", port="COM3")
    """
    if mode.lower() == "sim":
        model = kwargs.get("model")
        data = kwargs.get("data")
        if model is None or data is None:
            raise ValueError("SimRobotBridge requires 'model' and 'data' arguments.")
        return SimRobotBridge(model=model, data=data, **{k: v for k, v in kwargs.items() if k not in ("model", "data")})
    elif mode.lower() == "real":
        return RealRobotBridge(**kwargs)
    else:
        raise ValueError(f"Unknown bridge mode: '{mode}'. Must be 'sim' or 'real'.")
