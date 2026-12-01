"""
KinBot / PookieBot Pure Pursuit Path Following Controller
========================================================
Implements Pure Pursuit trajectory tracking for 2D waypoints:
  1. Monotonic progress tracking along polyline segments (supports closed loops).
  2. Exact circle-segment lookahead intersection & turn-in-place alignment.
  3. Instant cooperative preemption via bridge.is_abort_requested() and <20cm E-STOP.
  4. 1:1 Sim-to-Real parity with SimRobotBridge and RealRobotBridge.
"""

import math
import time
from typing import List, Tuple, Dict, Any, Optional, Callable
import numpy as np


class PurePursuitController:
    """
    Pure Pursuit path tracker for differential drive chassis.
    """

    def __init__(
        self,
        bridge,
        step_sim_fn: Optional[Callable[[], None]] = None,
        lookahead_m: float = 0.28,
        base_speed_pwm: float = 125.0,
        goal_tolerance_m: float = 0.16,
        track_width_m: float = 0.15,
        steer_gain: float = 1.0,
    ):
        self.bridge = bridge
        self.step_sim_fn = step_sim_fn
        self.lookahead_m = lookahead_m
        self.base_speed = base_speed_pwm
        self.goal_tolerance = goal_tolerance_m
        self.track_width = track_width_m
        self.steer_gain = steer_gain

    def _tick_control_step(self):
        """Advance control + physics consistently."""
        if self.step_sim_fn:
            for _ in range(3):
                self.bridge.step()
                self.step_sim_fn()
        else:
            self.bridge.step()
            time.sleep(0.015)

    def follow_path(
        self,
        waypoints: List[Tuple[float, float]],
        max_duration_s: float = 30.0,
        face_callback: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Execute path tracking along a list of 2D waypoints [(x0, y0), (x1, y1), ...].
        """
        if not waypoints or len(waypoints) < 2:
            return {"success": False, "reason": "Path must contain at least 2 waypoints."}

        self.bridge.set_active_skill("PURE_PURSUIT")
        pts = np.array(waypoints, dtype=float)
        goal_pt = pts[-1]

        # Precompute cumulative path length to prevent closed-loop premature exit
        seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        total_path_len = float(np.sum(seg_lens))
        if total_path_len < 0.05:
            return {"success": False, "reason": "Drawn path is too short."}

        if face_callback:
            face_callback("CURIOUS", f"Following path ({len(pts)} waypoints)...")

        start_time = time.time()
        total_steps = 0
        progress_idx = 0

        while True:
            if self.bridge.is_abort_requested():
                self.bridge.stop()
                return {
                    "success": False,
                    "aborted": True,
                    "steps": total_steps,
                    "reason": "Stopped by user command.",
                }

            self._tick_control_step()
            total_steps += 1
            curr_x, curr_y, curr_yaw = self.bridge.get_pose()

            # Advance monotonic progress index forward along path
            progress_idx = self._advance_progress_idx(pts, progress_idx, curr_x, curr_y)

            # 1. Check distance to final goal ONLY after traversing into the final portion of the path
            dist_to_final = math.hypot(goal_pt[0] - curr_x, goal_pt[1] - curr_y)
            near_end_of_path = (progress_idx >= max(0, len(pts) - 2)) or (
                len(pts) > 3 and progress_idx >= int(0.75 * (len(pts) - 1)) and dist_to_final <= self.goal_tolerance
            )
            if near_end_of_path and dist_to_final <= self.goal_tolerance:
                self.bridge.stop()
                if face_callback:
                    face_callback("HAPPY", f"Completed trajectory in {total_steps} steps!")
                return {
                    "success": True,
                    "final_dist_to_goal": round(dist_to_final, 3),
                    "steps": total_steps,
                    "reason": "Reached destination waypoint.",
                }

            # 2. Check obstacle safety stop
            if self.bridge.is_safety_stop_active():
                self.bridge.stop()
                if face_callback:
                    face_callback("ALERT", "HAL Safety cutoff (<20 cm) along path!")
                return {
                    "success": False,
                    "safety_stop": True,
                    "reason": "Safety obstacle stop engaged along path.",
                    "steps": total_steps,
                }

            # 3. Check timeout / step budget
            if not self.step_sim_fn and (time.time() - start_time > max_duration_s):
                self.bridge.stop()
                return {"success": False, "reason": "Path following timeout.", "steps": total_steps}

            if self.step_sim_fn and total_steps > int(max_duration_s / 0.015):
                self.bridge.stop()
                return {"success": False, "reason": "Step budget exceeded.", "steps": total_steps}

            # 4. Find Lookahead Target Point along path starting from progress_idx
            lookahead_target = self._find_lookahead_point(pts, progress_idx, curr_x, curr_y)

            # 5. Transform target to robot local frame
            dx = lookahead_target[0] - curr_x
            dy = lookahead_target[1] - curr_y
            local_x = dx * math.cos(curr_yaw) + dy * math.sin(curr_yaw)
            local_y = -dx * math.sin(curr_yaw) + dy * math.cos(curr_yaw)

            dist_to_target = math.hypot(local_x, local_y)
            if dist_to_target < 1e-4:
                continue

            alpha = math.atan2(local_y, local_x)

            # If heading error is large (>70 deg), pivot in place toward lookahead first
            if abs(alpha) > 1.22:
                turn_pwm = 135.0
                if alpha > 0:
                    self.bridge.send_motors(-turn_pwm, turn_pwm)
                else:
                    self.bridge.send_motors(turn_pwm, -turn_pwm)
                continue

            # Pure pursuit curvature: kappa = 2 * sin(alpha) / L
            kappa = 2.0 * math.sin(alpha) / max(0.12, dist_to_target)

            # Kinematic differential-drive velocity allocation scaled by speed & track width
            turn_slowdown = max(0.35, math.cos(alpha))
            speed = self.base_speed * turn_slowdown
            # Boost effective curvature steering slightly for 4WD skid-steer friction
            steer = speed * kappa * (self.track_width * 2.2) * self.steer_gain

            left_pwm = float(np.clip(speed - steer, -220, 220))
            right_pwm = float(np.clip(speed + steer, -220, 220))
            self.bridge.send_motors(left_pwm, right_pwm)

    def _advance_progress_idx(self, pts: np.ndarray, progress_idx: int, curr_x: float, curr_y: float) -> int:
        """Advance progress index monotonically when the robot reaches/passes segment end pts[idx+1]."""
        idx = progress_idx
        while idx < len(pts) - 2:
            p_curr = pts[idx]
            p_next = pts[idx + 1]
            d_next = math.hypot(p_next[0] - curr_x, p_next[1] - curr_y)
            seg = p_next - p_curr
            seg_len2 = float(np.dot(seg, seg))
            passed_seg = False
            if seg_len2 > 1e-6:
                proj = float(np.dot(np.array([curr_x, curr_y]) - p_curr, seg)) / seg_len2
                passed_seg = proj >= 0.92 and d_next < max(self.lookahead_m * 1.4, 0.35)
            if d_next <= 0.24 or passed_seg:
                idx += 1
            else:
                break
        return idx

    def _find_lookahead_point(self, pts: np.ndarray, start_idx: int, curr_x: float, curr_y: float) -> np.ndarray:
        """
        Compute forward circle-segment lookahead intersection searching from start_idx.
        Never selects a backward entry intersection t1 when the circle already reaches past p2.
        """
        center = np.array([curr_x, curr_y], dtype=float)
        L = self.lookahead_m

        search_end = min(len(pts) - 1, start_idx + 2)
        for i in range(max(0, start_idx), search_end):
            p1 = pts[i]
            p2 = pts[i + 1]
            d = p2 - p1
            f = p1 - center

            a = float(np.dot(d, d))
            if a < 1e-8:
                continue
            b = 2.0 * float(np.dot(f, d))
            c = float(np.dot(f, f)) - L * L

            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                sqrt_disc = math.sqrt(disc)
                t2 = (-b + sqrt_disc) / (2.0 * a)
                if 0.0 <= t2 <= 1.0:
                    return p1 + t2 * d
                # If circle encompasses p2 (t2 > 1.0 and t1 < 1.0), continue to next segment or aim at p2

        next_idx = min(start_idx + 1, len(pts) - 1)
        if math.hypot(pts[next_idx, 0] - curr_x, pts[next_idx, 1] - curr_y) > 0.08:
            return pts[next_idx]
        return pts[-1]


# =====================================================================
# Standalone Unit Test
# =====================================================================
if __name__ == "__main__":
    import os
    import mujoco
    from core.hal import SimRobotBridge

    print("=== Testing KinBot/PookieBot Pure Pursuit Path Follower ===")
    xml_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "simulation", "models", "kinbot_home.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bridge = SimRobotBridge(model, data)

    def sim_step():
        mujoco.mj_step(model, data)

    controller = PurePursuitController(bridge, step_sim_fn=sim_step)

    test_path = [
        (0.0, 0.0),
        (0.3, 0.15),
        (0.6, 0.25),
        (0.9, 0.15),
        (1.1, -0.1),
    ]

    print(f"Executing test S-curve trajectory with {len(test_path)} waypoints...")
    res = controller.follow_path(test_path, max_duration_s=15.0)
    print(f"Result: {res}")
    assert res["success"], "Pure Pursuit failed to follow S-curve test path!"

    # Test closed square loop (must NOT finish in 1 step!)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    square_pts = [(0.0, 0.0), (0.6, 0.0), (0.6, 0.6), (0.0, 0.6), (0.0, 0.0)]
    res_sq = controller.follow_path(square_pts, max_duration_s=25.0)
    print(f"Closed square loop result: {res_sq}")
    assert res_sq["success"] and res_sq["steps"] > 100, f"Closed-loop bug: {res_sq}"

    print("\n✅ Pure Pursuit Verification Passed Successfully!")
