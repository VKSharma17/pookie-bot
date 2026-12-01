"""
KinBot / PookieBot Visual Servoing & Object Grounding
====================================================
Implements Image-Based Visual Servoing (IBVS) and spatial object grounding:
  1. Multi-target visual perception (Color segmentation, Contour tracking, ArUco fiducials).
  2. Closed-loop proportional-derivative visual servoing controller.
  3. True 360-degree exploratory yaw sweep when targets are out of view.
  4. Instant preemption via bridge.is_abort_requested() and Sim-to-Real parity.
"""

import math
import re
import time
from enum import Enum
from typing import Dict, Any, Optional, Tuple, List, Callable
import numpy as np
import cv2


class TargetType(str, Enum):
    RED_CUBE = "red_cube"
    YELLOW_BALL = "yellow_ball"
    GREEN_BOTTLE = "green_bottle"
    BLUE_BOX = "blue_box"
    DOCKING_STATION = "docking_station"
    ARUCO = "aruco"


# Natural language aliases mapping colloquial phrases to targets (matched by word boundary)
TARGET_ALIASES = {
    "red cube": TargetType.RED_CUBE,
    "red block": TargetType.RED_CUBE,
    "pillbox": TargetType.RED_CUBE,
    "pill box": TargetType.RED_CUBE,
    "medicine box": TargetType.RED_CUBE,
    "cube": TargetType.RED_CUBE,
    "block": TargetType.RED_CUBE,

    "yellow ball": TargetType.YELLOW_BALL,
    "yellow sphere": TargetType.YELLOW_BALL,
    "ball": TargetType.YELLOW_BALL,

    "green bottle": TargetType.GREEN_BOTTLE,
    "water bottle": TargetType.GREEN_BOTTLE,
    "milk bottle": TargetType.GREEN_BOTTLE,
    "bottle": TargetType.GREEN_BOTTLE,
    "water": TargetType.GREEN_BOTTLE,

    "blue box": TargetType.BLUE_BOX,
    "blue toy": TargetType.BLUE_BOX,
    "toy box": TargetType.BLUE_BOX,
    "toybox": TargetType.BLUE_BOX,
    "living room": TargetType.BLUE_BOX,
    "sofa": TargetType.BLUE_BOX,
    "chair": TargetType.BLUE_BOX,

    "docking station": TargetType.DOCKING_STATION,
    "charging station": TargetType.DOCKING_STATION,
    "charging pad": TargetType.DOCKING_STATION,
    "charger": TargetType.DOCKING_STATION,
    "dock": TargetType.DOCKING_STATION,
    "aruco": TargetType.ARUCO,
}


class TargetDetector:
    """
    Perception engine detecting color-coded objects and ArUco fiducial markers.
    """

    def __init__(self):
        self.dict_aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_detector = cv2.aruco.ArucoDetector(self.dict_aruco, self.aruco_params)

    @staticmethod
    def resolve_target(name: str) -> Optional[TargetType]:
        """Convert natural language string or enum value into TargetType enum."""
        raw = name.strip().lower()
        for t in TargetType:
            if raw == t.value:
                return t
        name_clean = raw.replace("_", " ")
        if name_clean in TARGET_ALIASES:
            return TARGET_ALIASES[name_clean]
        # Prefer longer phrase matches first, using word-boundary regex to prevent substring bugs
        for key in sorted(TARGET_ALIASES.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(key)}\b", name_clean):
                return TARGET_ALIASES[key]
        return None

    def detect(self, frame_rgb: np.ndarray, target: TargetType) -> Dict[str, Any]:
        """
        Detect specified target in RGB frame.
        Returns dictionary:
          - found: bool
          - centroid: (cx, cy) in pixels
          - error_x: normalized horizontal offset [-1.0 (left), 1.0 (right)]
          - area: pixel area
          - bbox: (x, y, w, h)
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return {"found": False, "target": target.value}

        height, width, _ = frame_rgb.shape
        center_x = width / 2.0

        if target in (TargetType.DOCKING_STATION, TargetType.ARUCO):
            preferred_id = 0 if target == TargetType.DOCKING_STATION else None
            return self._detect_aruco(frame_rgb, width, height, center_x, target=target, preferred_id=preferred_id)
        else:
            return self._detect_color(frame_rgb, target, width, height, center_x)

    def _detect_aruco(
        self,
        frame_rgb: np.ndarray,
        width: int,
        height: int,
        center_x: float,
        target: TargetType = TargetType.DOCKING_STATION,
        preferred_id: Optional[int] = 0,
    ) -> Dict[str, Any]:
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return {"found": False, "target": target.value}

        flat_ids = np.asarray(ids).flatten()
        chosen_idx = 0
        if preferred_id is not None:
            matches = np.where(flat_ids == preferred_id)[0]
            if len(matches) == 0:
                return {"found": False, "target": target.value}
            chosen_idx = int(matches[0])

        # OpenCV returns corners[i] with shape (1, 4, 2); reshape to (4, 2)
        c = np.asarray(corners[chosen_idx], dtype=np.float32).reshape(-1, 2)
        cx = float(np.mean(c[:, 0]))
        cy = float(np.mean(c[:, 1]))
        x_min, y_min = float(np.min(c[:, 0])), float(np.min(c[:, 1]))
        x_max, y_max = float(np.max(c[:, 0])), float(np.max(c[:, 1]))
        w = max(1.0, x_max - x_min)
        h = max(1.0, y_max - y_min)
        err_x = (cx - center_x) / center_x
        marker_id = int(flat_ids[chosen_idx])

        return {
            "found": True,
            "target": target.value,
            "marker_id": marker_id,
            "centroid": (round(cx, 1), round(cy, 1)),
            "error_x": round(err_x, 3),
            "bbox": (int(round(x_min)), int(round(y_min)), int(round(w)), int(round(h))),
            "area": int(round(w * h)),
        }

    def _detect_color(self, frame_rgb: np.ndarray, target: TargetType, width: int, height: int, center_x: float) -> Dict[str, Any]:
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        if target == TargetType.RED_CUBE:
            mask1 = cv2.inRange(hsv, np.array([0, 80, 80]), np.array([12, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([168, 80, 80]), np.array([180, 255, 255]))
            mask = mask1 | mask2
            min_area = 150

        elif target == TargetType.YELLOW_BALL:
            mask = cv2.inRange(hsv, np.array([16, 90, 90]), np.array([36, 255, 255]))
            min_area = 120

        elif target == TargetType.GREEN_BOTTLE:
            mask = cv2.inRange(hsv, np.array([38, 80, 80]), np.array([85, 255, 255]))
            min_area = 120

        elif target == TargetType.BLUE_BOX:
            # Restrict to bottom 75% of frame to avoid background skybox blue
            mask = cv2.inRange(hsv, np.array([95, 110, 80]), np.array([135, 255, 255]))
            mask[: int(height * 0.25), :] = 0
            min_area = 200
        else:
            return {"found": False, "target": target.value}

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"found": False, "target": target.value}

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < min_area:
            return {"found": False, "target": target.value}

        M = cv2.moments(largest)
        if M["m00"] == 0:
            return {"found": False, "target": target.value}

        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(largest)
        err_x = (cx - center_x) / center_x

        return {
            "found": True,
            "target": target.value,
            "centroid": (round(cx, 1), round(cy, 1)),
            "error_x": round(err_x, 3),
            "bbox": (int(x), int(y), int(w), int(h)),
            "area": int(area),
        }


class VisualServoingController:
    """
    Closed-loop Image-Based Visual Servoing (IBVS) Controller.
    Steers the 4WD chassis to center the target in frame and drives forward
    until the ultrasonic rangefinder detects the target at the stopping distance.
    """

    def __init__(
        self,
        bridge,
        vision,
        step_sim_fn: Optional[Callable[[], None]] = None,
        kp_yaw: float = 95.0,
        kd_yaw: float = 20.0,
        base_speed_pwm: float = 115.0,
    ):
        self.bridge = bridge
        self.vision = vision
        self.step_sim_fn = step_sim_fn
        self.detector = TargetDetector()
        self.kp_yaw = kp_yaw
        self.kd_yaw = kd_yaw
        self.base_speed = base_speed_pwm

    def _tick_control_step(self):
        """Advance control + physics consistently (3x 5ms substeps in sim, 15ms sleep in GUI/real)."""
        if self.step_sim_fn:
            for _ in range(3):
                self.bridge.step()
                self.step_sim_fn()
        else:
            self.bridge.step()
            time.sleep(0.015)

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def navigate_to_target(
        self,
        target_name: str,
        stop_dist_m: float = 0.22,
        max_duration_s: float = 20.0,
        face_callback: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Full autonomous navigation pipeline to named target:
          1. Resolve target.
          2. Sweep full 360 degrees if target is not initially visible.
          3. Continuous visual servoing with PD yaw alignment and speed modulation.
          4. Halt smoothly at stop_dist_m or immediately on abort / hardware <20cm E-STOP.
        """
        target = self.detector.resolve_target(target_name)
        if target is None:
            return {
                "success": False,
                "reason": f"Unknown target '{target_name}'. Available: red cube, yellow ball, green bottle, blue box, dock.",
            }

        skill_tag = "IBVS_ARUCO_DOCK" if target in (TargetType.DOCKING_STATION, TargetType.ARUCO) else "IBVS_TARGET"
        self.bridge.set_active_skill(skill_tag)

        if face_callback:
            face_callback("CURIOUS", f"Looking for the {target.value.replace('_', ' ')}...")

        if self.bridge.is_abort_requested():
            self.bridge.stop()
            return {"success": False, "aborted": True, "reason": "Aborted by stop command."}

        # Step 1: Initial Acquisition
        frame = self.vision.capture_frame()
        det = self.detector.detect(frame, target)

        if not det["found"]:
            found = self._exploratory_scan(target)
            if self.bridge.is_abort_requested():
                self.bridge.stop()
                return {"success": False, "aborted": True, "reason": "Aborted by stop command."}
            if not found:
                if face_callback:
                    face_callback("ALERT", f"Could not find {target.value.replace('_', ' ')} in the room!")
                return {"success": False, "reason": f"Target '{target.value}' not found in 360-degree sweep."}

        if face_callback:
            face_callback("HAPPY", f"Locked onto {target.value.replace('_', ' ')}! Approaching safely.")

        # Step 2: Visual Servoing Control Loop
        start_time = time.time()
        prev_error_x = 0.0
        consecutive_lost = 0
        total_steps = 0
        last_det = det

        while True:
            if self.bridge.is_abort_requested():
                self.bridge.stop()
                return {"success": False, "aborted": True, "steps": total_steps, "reason": "Aborted by stop command."}

            self._tick_control_step()
            total_steps += 1
            sonar_m = self.bridge.get_sonar_distance()

            # Stopping condition 1: Sonar reach
            if sonar_m <= stop_dist_m:
                self.bridge.stop()
                if face_callback:
                    face_callback("LOVING", f"Arrived at {target.value.replace('_', ' ')} ({sonar_m*100:.1f} cm).")
                return {
                    "success": True,
                    "target": target.value,
                    "final_sonar_m": round(sonar_m, 3),
                    "steps": total_steps,
                    "reason": "Arrived at target distance.",
                }

            # Stopping condition 2: Hardware safety cutoff
            if self.bridge.is_safety_stop_active():
                self.bridge.stop()
                if face_callback:
                    face_callback("ALERT", "HAL Safety cutoff engaged (<20 cm).")
                return {
                    "success": True,
                    "target": target.value,
                    "final_sonar_m": round(sonar_m, 3),
                    "steps": total_steps,
                    "reason": "Safety stop limit reached.",
                }

            # Check timeout
            if not self.step_sim_fn and (time.time() - start_time > max_duration_s):
                self.bridge.stop()
                return {"success": False, "reason": "Navigation timeout exceeded."}

            if self.step_sim_fn and total_steps > int(max_duration_s / 0.015):
                self.bridge.stop()
                return {"success": False, "reason": "Simulation step budget exceeded."}

            # Capture visual frame every 3rd control tick (~22 Hz phone camera cadence)
            if total_steps % 3 == 1:
                frame = self.vision.capture_frame()
                det = self.detector.detect(frame, target)
                last_det = det
            else:
                det = last_det

            if not det["found"]:
                consecutive_lost += 1
                # Close-range terminal blind-zone cruise if target was centered just before leaving FOV
                if sonar_m < 0.50 and abs(prev_error_x) < 0.28 and consecutive_lost <= 45:
                    self.bridge.send_motors(85.0, 85.0)
                    continue
                if consecutive_lost > 18:
                    self.bridge.stop()
                    found = self._exploratory_scan(target)
                    if self.bridge.is_abort_requested():
                        self.bridge.stop()
                        return {"success": False, "aborted": True, "reason": "Aborted by stop command."}
                    if not found:
                        return {"success": False, "reason": "Target lost during tracking."}
                    consecutive_lost = 0
                continue

            consecutive_lost = 0
            err_x = det["error_x"]
            d_err = err_x - prev_error_x
            prev_error_x = err_x

            # Stopping condition 3: Close visual proximity fallback (only when sonar < 0.45 m)
            if det["bbox"][2] > (frame.shape[1] * 0.65) and sonar_m < 0.45:
                self.bridge.stop()
                return {
                    "success": True,
                    "target": target.value,
                    "final_sonar_m": round(sonar_m, 3),
                    "steps": total_steps,
                    "reason": "Visual bounding box threshold reached.",
                }

            # Steering Control: PD Controller on horizontal error
            yaw_cmd = (self.kp_yaw * err_x) + (self.kd_yaw * d_err)
            alignment_factor = max(0.15, 1.0 - abs(err_x))
            v_forward = self.base_speed * alignment_factor

            left_pwm = float(np.clip(v_forward + yaw_cmd, -255, 255))
            right_pwm = float(np.clip(v_forward - yaw_cmd, -255, 255))
            self.bridge.send_motors(left_pwm, right_pwm)

    def _exploratory_scan(self, target: TargetType, max_scan_steps: int = 380) -> bool:
        """Rotate in place up to a full 360-degree sweep until target is centered in view."""
        _, _, prev_yaw = self.bridge.get_pose()
        accumulated_yaw = 0.0

        for step_idx in range(max_scan_steps):
            if self.bridge.is_abort_requested():
                self.bridge.stop()
                return False

            self.bridge.send_motors(-145, 145)
            self._tick_control_step()

            _, _, curr_yaw = self.bridge.get_pose()
            accumulated_yaw += abs(self._wrap_angle(curr_yaw - prev_yaw))
            prev_yaw = curr_yaw

            if step_idx % 3 == 0:
                frame = self.vision.capture_frame()
                det = self.detector.detect(frame, target)
                if det["found"] and abs(det["error_x"]) < 0.35:
                    self.bridge.stop()
                    return True

            if accumulated_yaw >= (2.0 * math.pi + 0.25) and step_idx > 20:
                break

        self.bridge.stop()
        return False


# =====================================================================
# Standalone Unit Test
# =====================================================================
if __name__ == "__main__":
    import os
    import mujoco
    from core.hal import SimRobotBridge
    from core.vision import SimVision

    print("=== Testing KinBot/PookieBot Visual Servoing & Perception ===")
    xml_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "simulation", "models", "pookiebot.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bridge = SimRobotBridge(model, data)
    vision = SimVision(model, data, camera_name="robot_eye_camera")

    detector = TargetDetector()
    frame = vision.capture_frame()

    print("\n1. Testing Object Perception from Camera View:")
    for target in [TargetType.RED_CUBE, TargetType.YELLOW_BALL, TargetType.GREEN_BOTTLE, TargetType.DOCKING_STATION]:
        res = detector.detect(frame, target)
        print(f"  Target '{target.value}': found={res['found']}, centroid={res.get('centroid')}, error_x={res.get('error_x')}")
    dock_det = detector.detect(frame, TargetType.DOCKING_STATION)
    assert dock_det["found"] and abs(dock_det["error_x"]) < 0.05, f"ArUco centering bug: {dock_det}"

    def sim_step():
        mujoco.mj_step(model, data)

    controller = VisualServoingController(bridge, vision, step_sim_fn=sim_step)

    print("\n2. Testing Visual Servoing to 'red cube':")
    result = controller.navigate_to_target("red cube", stop_dist_m=0.22)
    print(f"  Result: {result}")
    assert result["success"] and result["final_sonar_m"] <= 0.25, f"Visual servoing failed: {result}"

    print("\n3. Testing Full 360-Sweep Acquisition to off-axis 'blue box':")
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    res_blue = controller.navigate_to_target("blue box", stop_dist_m=0.22, max_duration_s=20.0)
    print(f"  Result: {res_blue}")
    assert res_blue["success"], f"Off-axis servoing failed: {res_blue}"

    vision.close()
    print("\n✅ Visual Servoing Verification Passed Successfully!")
