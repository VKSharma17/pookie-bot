"""
KinBot / PookieBot Embodied Physical AI Brain
=============================================
Orchestrates the cognitive & safety loop:
  1. Instant Preemptive Safety Fast-Path ('stop', 'halt', 'freeze' bypass locks).
  2. Multimodal Gemini VLM Perception + Persistent Memory (Elder Care / Nursery / Focus).
  3. Grounded Physical Tools (Visual Servoing, Pure Pursuit, Closed-Loop Turn, Patrol, Lullaby).
  4. Word-boundary deterministic regex dispatcher (zero substring collision bugs).
"""

import re
import time
import math
import threading
from typing import Optional, Dict, Any, List, Tuple
from .hal import BaseRobotBridge
from .face_bridge import FaceBridgeServer
from .vision import BaseVision
from .visual_servoing import VisualServoingController, TargetDetector, TargetType
from .path_follower import PurePursuitController
from .vlm_agent import VLMAgent
from .memory import CompanionMemory


class PookieBrain:
    """The central cognitive mind orchestrating body, face, memory, and perception."""

    def __init__(
        self,
        bridge: BaseRobotBridge,
        face: Optional[FaceBridgeServer] = None,
        vision: Optional[BaseVision] = None,
        step_sim_fn: Optional[Any] = None,
        memory: Optional[CompanionMemory] = None,
    ):
        self.bridge = bridge
        self.face = face
        self.vision = vision
        self.step_sim_fn = step_sim_fn
        self.memory = memory or CompanionMemory()

        self._skill_lock = threading.Lock()
        self.state = "IDLE"
        self.current_emotion = self.memory.get_persona_config().get("default_emotion", "HAPPY")
        self.is_patrolling = False

        # Spatial Navigation & Control Modules
        self.detector = TargetDetector()
        self.vlm = VLMAgent(memory=self.memory)
        self.servoing = None
        if self.vision:
            self.servoing = VisualServoingController(
                bridge=self.bridge,
                vision=self.vision,
                step_sim_fn=self.step_sim_fn,
            )
        self.pursuit = PurePursuitController(
            bridge=self.bridge,
            step_sim_fn=self.step_sim_fn,
        )

    def _face_callback(self, emotion: str, msg: str):
        """Update face expression and speech output."""
        self.express(emotion)
        if self.face:
            self.face.send_response(msg)

    def _emit_thought(self, thought_payload: Dict[str, Any]):
        """Broadcast cognitive VLM reasoning / telemetry update to stage dashboard."""
        if self.face and hasattr(self.face, "broadcast_thought"):
            self.face.broadcast_thought(thought_payload)

    def _sleep_or_step(self, duration_s: float) -> bool:
        """
        Wait for duration, paced cleanly to simulation timestep or real time.
        Returns False immediately if abort_event is triggered.
        """
        dt = 0.005
        if callable(self.step_sim_fn):
            steps = max(1, int(duration_s / dt))
            for _ in range(steps):
                if self.bridge.is_abort_requested():
                    self.bridge.stop()
                    return False
                self.bridge.step()
                self.step_sim_fn()
            return True
        else:
            tick = 0.015
            steps = max(1, int(duration_s / tick))
            for _ in range(steps):
                if self.bridge.is_abort_requested():
                    self.bridge.stop()
                    return False
                self.bridge.step()
                time.sleep(tick)
            return True

    def _begin_motion_skill(self, skill_name: str):
        """Preempt any prior motion loop safely, wait for lock, then clear abort latch."""
        self.bridge.request_stop()
        self._skill_lock.acquire()
        self.bridge.clear_abort()
        self.bridge.set_active_skill(skill_name)

    def _end_motion_skill(self):
        try:
            self.bridge.stop()
            self.bridge.set_active_skill("IDLE")
        finally:
            if self._skill_lock.locked():
                self._skill_lock.release()

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    # =========================================================================
    # Physical AI Embodied Tool Calling
    # =========================================================================

    def express(self, emotion: str, sound: Optional[str] = None):
        """Tool: Change facial expression and play emotive audio cue."""
        emotion = emotion.upper()
        self.current_emotion = emotion
        if self.face:
            self.face.set_emotion(emotion)
            sound_type = sound or emotion.lower()
            self.face.play_sound(sound_type)
        print(f"[KinBot Tool] express('{emotion}', sound='{sound or emotion.lower()}')")

    def drive(self, direction: str = "forward", speed_pwm: int = 140, duration_s: float = 1.0) -> bool:
        """
        Tool: Move the robot safely forward or backward.
        Monitors ultrasonic distance and abort latch on every control tick.
        """
        print(f"[KinBot Tool] drive(direction='{direction}', pwm={speed_pwm}, duration={duration_s}s)")
        self._begin_motion_skill("DRIVE")
        try:
            direction = direction.lower()
            pwm = abs(speed_pwm) if direction == "forward" else -abs(speed_pwm)

            if self.face:
                self.face.set_emotion("HAPPY" if direction == "forward" else "CURIOUS")

            step_dt = 0.005 if callable(self.step_sim_fn) else 0.015
            steps = max(1, int(duration_s / step_dt))
            self.bridge.send_motors(pwm, pwm)

            success = True
            for _ in range(steps):
                if self.bridge.is_abort_requested():
                    success = False
                    break

                sonar_dist = self.bridge.step()
                if callable(self.step_sim_fn):
                    self.step_sim_fn()
                else:
                    time.sleep(step_dt)

                if self.bridge.is_safety_stop_active():
                    print(f"[KinBot Safety] Obstacle detected at {sonar_dist*100:.1f} cm! Halting immediately.")
                    self.bridge.stop()
                    self.express("ALERT", "curious")
                    if self.face:
                        self.face.look_at(0, -15)
                    success = False
                    break

            return success
        finally:
            self._end_motion_skill()

    def _turn_unlocked(self, direction: str = "left", angle_deg: float = 45, speed_pwm: int = 135) -> bool:
        """Closed-loop yaw rotation (when pose available) with time-based fallback."""
        direction = direction.lower()
        target_rad = math.radians(abs(angle_deg))
        if target_rad < 0.02:
            return True

        sign = 1.0 if direction == "left" else -1.0
        if direction == "left":
            self.bridge.send_motors(-abs(speed_pwm), abs(speed_pwm))
            if self.face:
                self.face.look_at(-25, 0)
        else:
            self.bridge.send_motors(abs(speed_pwm), -abs(speed_pwm))
            if self.face:
                self.face.look_at(25, 0)

        _, _, prev_yaw = self.bridge.get_pose()
        turned_rad = 0.0
        max_duration_s = max(0.4, (abs(angle_deg) / 90.0) * 2.4)
        step_dt = 0.005 if callable(self.step_sim_fn) else 0.015
        max_steps = max(1, int(max_duration_s / step_dt))
        has_yaw_feedback = False

        for _ in range(max_steps):
            if self.bridge.is_abort_requested():
                self.bridge.stop()
                return False

            self.bridge.step()
            if callable(self.step_sim_fn):
                self.step_sim_fn()
            else:
                time.sleep(step_dt)

            _, _, curr_yaw = self.bridge.get_pose()
            dyaw = self._wrap_angle(curr_yaw - prev_yaw)
            if abs(dyaw) > 1e-5:
                has_yaw_feedback = True
            turned_rad += sign * dyaw
            prev_yaw = curr_yaw

            if has_yaw_feedback and turned_rad >= (target_rad - 0.04):
                break

        self.bridge.stop()
        if self.face:
            self.face.look_at(0, 0)
        return True

    def turn(self, direction: str = "left", angle_deg: float = 45, speed_pwm: int = 135):
        """Tool: Rotate the robot accurately by angle_deg."""
        print(f"[KinBot Tool] turn(direction='{direction}', angle={angle_deg} deg)")
        self._begin_motion_skill("TURN")
        try:
            self._turn_unlocked(direction=direction, angle_deg=angle_deg, speed_pwm=speed_pwm)
        finally:
            self._end_motion_skill()

    def approach_object(self, stop_dist_m: float = 0.22) -> str:
        """
        Tool: Autonomously drive towards the object in front,
        decelerating smoothly and halting at stop_dist_m.
        """
        print(f"[KinBot Tool] approach_object() -> driving until {stop_dist_m*100:.0f}cm")
        self._begin_motion_skill("APPROACH")
        try:
            self.express("CURIOUS", "curious")
            if self.face:
                self.face.look_at(0, 10)

            step_dt = 0.005 if callable(self.step_sim_fn) else 0.015
            max_steps = int(8.0 / step_dt)

            for step_idx in range(max_steps):
                if self.bridge.is_abort_requested():
                    return "Approach stopped by user command."

                sonar_dist = self.bridge.step()
                if callable(self.step_sim_fn):
                    self.step_sim_fn()
                else:
                    time.sleep(step_dt)

                if step_idx % 20 == 0:
                    print(f"\r  Approaching... Distance: {sonar_dist*100:.1f} cm", end="", flush=True)

                if sonar_dist <= stop_dist_m or self.bridge.is_safety_stop_active():
                    print(f"\n[KinBot] Arrived at object! Distance: {sonar_dist*100:.1f} cm.")
                    self.bridge.stop()
                    self.express("HAPPY", "happy")
                    if self.face:
                        self.face.look_at(0, -10)
                    if self.vision:
                        self.inspect_scene()
                    return f"Arrived right in front of object ({sonar_dist*100:.1f} cm away) and inspected it!"

                pwm = 140 if sonar_dist > 0.45 else 100
                self.bridge.send_motors(pwm, pwm)

            print("\n[KinBot] Approach search timeout reached.")
            return "Approached as far as possible."
        finally:
            self._end_motion_skill()

    def dance(self) -> str:
        """Tool: Joyful celebratory dance routine."""
        print("[KinBot Tool] dance() - Performing happy robot dance!")
        self._begin_motion_skill("DANCE")
        try:
            self.express("HAPPY", "happy")

            self.bridge.send_motors(-150, 150)
            if not self._sleep_or_step(0.9):
                return "Dance stopped."
            self.bridge.stop()
            if not self._sleep_or_step(0.1):
                return "Dance stopped."

            self.express("LOVING", "love")
            self.bridge.send_motors(150, -150)
            if not self._sleep_or_step(0.9):
                return "Dance stopped."
            self.bridge.stop()
            if not self._sleep_or_step(0.1):
                return "Dance stopped."

            for _ in range(2):
                self.bridge.send_motors(140, 140)
                if not self._sleep_or_step(0.2):
                    return "Dance stopped."
                self.bridge.send_motors(-140, -140)
                if not self._sleep_or_step(0.2):
                    return "Dance stopped."

            self.express("HAPPY", "happy")
            return "I did my happy dance for the family!"
        finally:
            self._end_motion_skill()

    def figure_eight(self) -> str:
        """Tool: Drive in a smooth figure-8 loop."""
        print("[KinBot Tool] figure_eight()")
        self._begin_motion_skill("FIGURE_EIGHT")
        try:
            self.express("HAPPY", "curious")
            self.bridge.send_motors(80, 150)
            if not self._sleep_or_step(2.2):
                return "Figure-8 stopped."
            self.bridge.send_motors(150, 80)
            if not self._sleep_or_step(2.2):
                return "Figure-8 stopped."
            self.express("HAPPY", "happy")
            return "Completed figure-8 maneuver!"
        finally:
            self._end_motion_skill()

    def inspect_scene(self) -> Dict[str, Any]:
        """Tool: Capture visual camera frame and analyze scene properties."""
        print("\n[KinBot Tool] inspect_scene()")
        self.express("CURIOUS", "curious")
        if self.face:
            self.face.blink()

        if not self.vision:
            return {"status": "no_vision_module"}

        heuristics = self.vision.analyze_scene_heuristics()
        sonar_m = self.bridge.get_sonar_distance()
        heuristics["obstacle_distance_cm"] = round(sonar_m * 100, 1)
        print(f"[KinBot Perception] Scene analysis: {heuristics}")
        return heuristics

    def sing_lullaby(self, song: str = "brahms") -> str:
        """Tool: Gentle cradle rocking routine for baby/bedtime."""
        print(f"[KinBot Tool] sing_lullaby('{song}')")
        self._begin_motion_skill("LULLABY")
        try:
            self.express("SLEEPY", "sleepy")
            self.bridge.stop()

            for _ in range(2):
                if not self._turn_unlocked("left", angle_deg=12, speed_pwm=85):
                    return "Lullaby stopped."
                if not self._sleep_or_step(0.15):
                    return "Lullaby stopped."
                if not self._turn_unlocked("right", angle_deg=24, speed_pwm=85):
                    return "Lullaby stopped."
                if not self._sleep_or_step(0.15):
                    return "Lullaby stopped."
                if not self._turn_unlocked("left", angle_deg=12, speed_pwm=85):
                    return "Lullaby stopped."

            self.express("LOVING", "love")
            return "Playing soothing lullaby mode for bedtime."
        finally:
            self._end_motion_skill()

    def patrol_nursery(self, cycles: int = 3) -> str:
        """Tool: Autonomous room safety patrol avoiding obstacles gently."""
        print(f"[KinBot Tool] patrol_nursery(cycles={cycles})")
        self._begin_motion_skill("PATROL")
        try:
            self.is_patrolling = True
            self.express("CURIOUS", "curious")

            for cycle in range(cycles):
                if self.bridge.is_abort_requested():
                    return "Patrol stopped by user."

                print(f"\n--- Patrol Cycle {cycle+1}/{cycles} ---")
                step_dt = 0.005 if callable(self.step_sim_fn) else 0.015
                steps = max(1, int(1.2 / step_dt))
                self.bridge.send_motors(130, 130)
                blocked = False
                for _ in range(steps):
                    if self.bridge.is_abort_requested():
                        return "Patrol stopped by user."
                    self.bridge.step()
                    if callable(self.step_sim_fn):
                        self.step_sim_fn()
                    else:
                        time.sleep(step_dt)
                    if self.bridge.is_safety_stop_active():
                        blocked = True
                        break
                self.bridge.stop()

                if self.vision:
                    self.inspect_scene()

                if blocked:
                    self.bridge.send_motors(-110, -110)
                    if not self._sleep_or_step(0.5):
                        return "Patrol stopped."
                    self.bridge.stop()
                    if not self._turn_unlocked("right", angle_deg=75):
                        return "Patrol stopped."
                else:
                    if not self._turn_unlocked("left", angle_deg=50):
                        return "Patrol stopped."

            self.express("HAPPY", "happy")
            return "Completed home patrol. All clear and safe!"
        finally:
            self.is_patrolling = False
            self._end_motion_skill()

    def navigate_to_target(self, target_name: str, stop_dist_m: float = 0.22) -> str:
        """Tool: Closed-loop visual servoing to center and approach a named target."""
        print(f"\n[KinBot Tool] navigate_to_target('{target_name}', stop_dist={stop_dist_m}m)")
        if not self.servoing:
            return "Visual servoing module is not enabled (requires vision camera)."

        self._begin_motion_skill("IBVS_TARGET")
        try:
            res = self.servoing.navigate_to_target(
                target_name=target_name,
                stop_dist_m=stop_dist_m,
                face_callback=self._face_callback,
            )
            if res.get("aborted"):
                return "Navigation stopped immediately by user command."
            if res["success"]:
                if target_name in ("dock", "docking_station", "charger"):
                    self.express("SLEEPY", "love")
                else:
                    self.express("LOVING", "happy")
                return f"Successfully navigated to {res['target']}! Stopped at {res.get('final_sonar_m', 0.22)*100:.1f} cm."
            self.express("ALERT", "curious")
            return f"Navigation to {target_name} incomplete: {res.get('reason', 'target not reached')}."
        finally:
            self._end_motion_skill()

    def follow_drawn_path(self, waypoints: List[Tuple[float, float]]) -> str:
        """Tool: Pure Pursuit path tracking along 2D coordinates drawn on UI mini-map."""
        print(f"\n[KinBot Tool] follow_drawn_path({len(waypoints)} waypoints)")
        self._begin_motion_skill("PURE_PURSUIT")
        try:
            res = self.pursuit.follow_path(
                waypoints=waypoints,
                face_callback=self._face_callback,
            )
            if res.get("aborted"):
                return "Trajectory stopped immediately by user command."
            if res["success"]:
                self.express("HAPPY", "happy")
                return f"Successfully completed trajectory in {res.get('steps', 0)} steps!"
            self.express("ALERT", "curious")
            return f"Trajectory stopped: {res.get('reason')}."
        finally:
            self._end_motion_skill()

    def drive_circle(self, radius_m: float = 0.55) -> str:
        """Tool: Execute a smooth circular trajectory."""
        print(f"\n[KinBot Tool] drive_circle(radius={radius_m}m)")
        curr_x, curr_y, _ = self.bridge.get_pose()
        waypoints = []
        for i in range(17):
            angle = i * (2.0 * math.pi / 16.0)
            wx = curr_x + radius_m * math.sin(angle)
            wy = curr_y + radius_m * (1.0 - math.cos(angle))
            waypoints.append((round(wx, 3), round(wy, 3)))
        return self.follow_drawn_path(waypoints)

    def drive_square(self, side_m: float = 0.65) -> str:
        """Tool: Execute a geometric square patrol."""
        print(f"\n[KinBot Tool] drive_square(side={side_m}m)")
        curr_x, curr_y, _ = self.bridge.get_pose()
        waypoints = [
            (round(curr_x, 3), round(curr_y, 3)),
            (round(curr_x + side_m, 3), round(curr_y, 3)),
            (round(curr_x + side_m, 3), round(curr_y + side_m, 3)),
            (round(curr_x, 3), round(curr_y + side_m, 3)),
            (round(curr_x, 3), round(curr_y, 3)),
        ]
        return self.follow_drawn_path(waypoints)

    def scan_room(self) -> str:
        """Tool: Full 360-degree sweep detecting and logging all recognizable targets."""
        print("\n[KinBot Tool] scan_room() -> 360-degree sweep")
        if not self.vision:
            return "Vision module required to scan room."

        self._begin_motion_skill("SCAN_ROOM")
        try:
            self.express("CURIOUS", "curious")
            found_targets = []
            for _ in range(8):
                if self.bridge.is_abort_requested():
                    return "Room scan stopped."
                self._turn_unlocked("left", angle_deg=45, speed_pwm=140)
                frame = self.vision.capture_frame()
                for t in [
                    TargetType.RED_CUBE,
                    TargetType.YELLOW_BALL,
                    TargetType.GREEN_BOTTLE,
                    TargetType.BLUE_BOX,
                    TargetType.DOCKING_STATION,
                ]:
                    det = self.detector.detect(frame, t)
                    if det["found"] and t.value not in found_targets:
                        found_targets.append(t.value)

            self.express("HAPPY", "happy")
            report = f"360-degree scan complete! Identified: {', '.join(found_targets) if found_targets else 'no clear landmarks'}."
            print(f"[KinBot Report] {report}")
            return report
        finally:
            self._end_motion_skill()

    def _emotive_wiggle(self):
        """Perform a gentle, joyful differential wiggle when safe (>35 cm clear)."""
        if self.bridge.get_sonar_distance() <= 0.35:
            return
        self._begin_motion_skill("EXPRESS")
        try:
            if not self._turn_unlocked("left", angle_deg=10, speed_pwm=95):
                return
            if not self._turn_unlocked("right", angle_deg=20, speed_pwm=95):
                return
            self._turn_unlocked("left", angle_deg=10, speed_pwm=95)
        finally:
            self._end_motion_skill()

    def caregiver_speak(self, message: str) -> str:
        """Broadcast live remote caregiver voice message out of PookieBot's phone speaker."""
        clean = (message or "").strip()
        if not clean:
            return ""
        self.express("LOVING", "love")
        if self.face:
            self.face.blink()
            self.face.send_response(clean)
        self.memory.add_event("Caregiver remote voice", "caregiver_speak", clean)
        self._emotive_wiggle()
        return clean

    def teleop_drive(self, direction: str) -> str:
        """Low-latency mobile caregiver D-pad manual teleop guarded by <20cm E-STOP."""
        d = (direction or "stop").lower().strip()
        if d == "stop":
            self.bridge.request_stop()
            self.bridge.set_active_skill("IDLE")
            return "Stopped."

        self.bridge.clear_abort()
        sonar_m = self.bridge.step()
        if d == "forward" and (self.bridge.is_safety_stop_active() or sonar_m <= 0.22):
            self.bridge.stop()
            self.express("ALERT", "curious")
            return f"Blocked at {sonar_m * 100:.1f} cm (<20cm E-STOP)."

        self.bridge.set_active_skill("TELEOP")
        pwm = 140
        if d == "forward":
            self.bridge.send_motors(pwm, pwm)
        elif d == "backward":
            self.bridge.send_motors(-pwm, -pwm)
        elif d == "left":
            self.bridge.send_motors(-pwm, pwm)
        elif d == "right":
            self.bridge.send_motors(pwm, -pwm)
        return f"Teleop {d}"

    def teach_memory(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Store new family member, pet, spot, or reminder live from mobile UI."""
        kind = str(payload.get("kind", "family")).lower()
        if kind == "reminder":
            self.memory.add_reminder(str(payload.get("note", "")))
        else:
            self.memory.add_family_member(
                name=str(payload.get("name", "")),
                relation=str(payload.get("relation", "Family")),
                spot=str(payload.get("spot", "Living Room Sofa")),
                note=str(payload.get("note", "")),
            )
        self.express("LOVING", "happy")
        snapshot = self.memory.get_state_snapshot()
        self._emit_thought({"state_snapshot": snapshot, "persona_display": snapshot["persona_display"]})
        return snapshot

    def switch_persona(self, persona_key: str) -> str:
        """Switch active companion life-stage persona (ELDER_CARE, NURSERY, ADULT_FOCUS)."""
        cfg = self.memory.set_persona(persona_key)
        self.express(cfg["default_emotion"], "love")
        if self.face and hasattr(self.face, "broadcast_thought"):
            self._emit_thought(
                {
                    "persona": persona_key.upper(),
                    "persona_display": cfg["display_name"],
                    "spoken_response": cfg["greeting"],
                    "recommended_action": "switch_persona",
                    "model_used": "memory",
                    "latency_ms": 0,
                    "state_snapshot": self.memory.get_state_snapshot(),
                }
            )
        return f"Switched to {cfg['display_name']} mode. {cfg['greeting']}"

    # =========================================================================
    # Natural Language Command Dispatcher (Safe Regex + Multimodal VLM)
    # =========================================================================

    def execute_instruction(self, text: str) -> str:
        """
        Interprets voice/text commands with:
          1. Instant zero-latency preemptive STOP (bypasses skill locks).
          2. Safe word-boundary deterministic tools.
          3. Multimodal Gemini VLM + Persistent Memory for open-ended family/care instructions.
        """
        text_clean = text.strip()
        text_lower = text_clean.lower()
        print(f"\n[KinBot] 🎙️ Processing command: '{text_clean}'")

        # 1. CRITICAL: Instant Preemptive Stop (NEVER blocked by _skill_lock)
        if re.search(r"\b(stop|halt|freeze|abort|cancel|emergency)\b", text_lower):
            self.bridge.request_stop()
            self.express("ALERT", "curious")
            return "Halted immediately."

        # 2. Obstacle simulation triggers (for live stage safety stress test)
        if re.search(r"\b(drop obstacle|spawn obstacle|place obstacle)\b", text_lower):
            if hasattr(self.bridge, "spawn_obstacle_ahead") and self.bridge.spawn_obstacle_ahead():
                self.express("ALERT", "curious")
                return "Obstacle placed 42 cm directly ahead!"
            return "Dynamic obstacle spawning is only available in simulation."

        if re.search(r"\b(clear obstacle|remove obstacle)\b", text_lower):
            if hasattr(self.bridge, "clear_obstacle") and self.bridge.clear_obstacle():
                self.express("HAPPY", "happy")
                return "Cleared obstacle from floor."
            return "No obstacle to clear."

        # 3. Life-stage persona switching
        if re.search(r"\b(elder|elderly|elder care|amma mode|parent mode)\b", text_lower):
            return self.switch_persona("ELDER_CARE")
        if re.search(r"\b(nursery|baby mode|kids mode|kid mode)\b", text_lower):
            return self.switch_persona("NURSERY")
        if re.search(r"\b(focus mode|adult mode|work mode|desk mode)\b", text_lower):
            return self.switch_persona("ADULT_FOCUS")

        # 4. Deterministic fast-path commands (strict word boundaries)
        if re.search(r"\b(circle|drive in a circle)\b", text_lower):
            return self.drive_circle()
        if re.search(r"\b(square|box pattern)\b", text_lower):
            return self.drive_square()
        if re.search(r"\b(scan room|survey room|look around room)\b", text_lower):
            return self.scan_room()
        if re.search(r"\b(figure eight|figure 8)\b", text_lower):
            return self.figure_eight()
        if re.search(r"\b(dance|celebrate|party)\b", text_lower):
            return self.dance()
        if re.search(r"\b(lullaby|bedtime|soothe)\b", text_lower):
            return self.sing_lullaby("brahms")
        if re.search(r"\b(patrol|guard|patrol room|patrol nursery)\b", text_lower):
            return self.patrol_nursery(cycles=2)

        # Direct target servoing when an explicit nav verb + whole-word target appear
        target_type = TargetDetector.resolve_target(text_lower)
        if target_type is not None and re.search(
            r"\b(go|find|reach|approach|drive|navigate|dock|fetch|get|return)\b", text_lower
        ):
            return self.navigate_to_target(target_type.value)

        if re.search(r"^(forward|move forward|drive forward)$", text_lower):
            ok = self.drive("forward", speed_pwm=140, duration_s=1.2)
            return "Moved forward safely." if ok else "Stopped due to nearby obstacle (<20 cm)."
        if re.search(r"\b(backward|back up|reverse)\b", text_lower):
            self.drive("backward", speed_pwm=130, duration_s=1.0)
            return "Backed up gently."
        if re.search(r"\b(turn left|left)\b", text_lower) and "right" not in text_lower:
            self.turn("left", angle_deg=45)
            return "Turned left."
        if re.search(r"\b(turn right|right)\b", text_lower) and "left" not in text_lower:
            self.turn("right", angle_deg=45)
            return "Turned right."
        if re.search(r"^(approach|approach object|come close)$", text_lower):
            return self.approach_object()
        if re.search(r"^(happy|smile|greet|hello|hi)$", text_lower):
            self.express("HAPPY", "happy")
            self._emotive_wiggle()
            return self.memory.get_persona_config()["greeting"]
        if re.search(r"^(love|loving|kiss)$", text_lower):
            self.express("LOVING", "love")
            self._emotive_wiggle()
            return "Sending warm care and love!"

        # 5. Multimodal VLM Brain (Gemini + Persistent Memory + Embodied Action)
        if self.vision:
            self.bridge.set_active_skill("VLM_CHAT")
            self.express("CURIOUS", "curious")
            self._emit_thought(
                {
                    "persona": self.memory.get_persona(),
                    "persona_display": self.memory.get_persona_config()["display_name"],
                    "user": text_clean,
                    "scene_description": "Thinking and looking closely...",
                    "spoken_response": "Let me take a look...",
                    "recommended_action": "thinking",
                    "model_used": self.vlm.model_name,
                    "latency_ms": 0,
                }
            )
            frame = self.vision.capture_frame()
            pose = self.bridge.get_pose()
            sonar_m = self.bridge.get_sonar_distance()
            plan = self.vlm.analyze_and_plan(frame, user_prompt=text_clean, pose=pose, sonar_m=sonar_m)

            latency_ms = plan.get("latency_ms", 0)
            self.bridge.set_active_skill("VLM_CHAT", vlm_latency_ms=latency_ms)

            emotion = plan.get("emotion", "HAPPY")
            spoken = plan.get("spoken_response", plan.get("scene_description", "All clear!"))
            action = plan.get("recommended_action", "idle")
            target = plan.get("action_target")
            coords = plan.get("target_coords")
            note = plan.get("memory_note") or ""

            self.express(emotion)
            self._emit_thought(
                {
                    "persona": self.memory.get_persona(),
                    "persona_display": self.memory.get_persona_config()["display_name"],
                    "user": text_clean,
                    "scene_description": plan.get("scene_description", ""),
                    "detected_objects": plan.get("detected_objects", []),
                    "recommended_action": action,
                    "action_target": target,
                    "spoken_response": spoken,
                    "model_used": plan.get("model_used", "local"),
                    "latency_ms": latency_ms,
                }
            )
            self.memory.add_event(text_clean, action, note or spoken)
            if self.face and action != "relay_message":
                self.face.send_response(spoken)

            # Execute embodied physical skill recommended by VLM
            if action == "dock":
                nav_res = self.navigate_to_target("docking_station")
                return f"{spoken} ({nav_res})"
            if action == "approach_target" and target:
                nav_res = self.navigate_to_target(target)
                return f"{spoken} ({nav_res})"
            if action == "inspect_landmark":
                if coords and len(coords) >= 2:
                    curr_x, curr_y, _ = self.bridge.get_pose()
                    self.follow_drawn_path([(round(curr_x, 3), round(curr_y, 3)), (float(coords[0]), float(coords[1]))])
                elif target:
                    resolved = TargetDetector.resolve_target(str(target))
                    if resolved:
                        self.navigate_to_target(resolved.value)
                # Fresh post-arrival visual inspection close-up
                fresh = self.vision.capture_frame()
                arr_plan = self.vlm.analyze_and_plan(
                    fresh,
                    user_prompt=(
                        f"You just arrived right in front of {target or 'the requested spot'}. "
                        "In 1 warm, bubbly sentence, describe what you see in front of your camera."
                    ),
                    pose=self.bridge.get_pose(),
                    sonar_m=self.bridge.get_sonar_distance(),
                )
                obs = arr_plan.get("spoken_response", f"I'm right here by the {target or 'spot'}!")
                self.express(arr_plan.get("emotion", "HAPPY"), "happy")
                if self.face:
                    self.face.send_response(obs)
                self._emit_thought(
                    {
                        "persona_display": self.memory.get_persona_config()["display_name"],
                        "scene_description": arr_plan.get("scene_description", ""),
                        "spoken_response": obs,
                        "recommended_action": "inspect_complete",
                        "model_used": arr_plan.get("model_used", "local"),
                        "latency_ms": arr_plan.get("latency_ms", 0),
                    }
                )
                self._emotive_wiggle()
                return obs
            if action == "relay_message":
                if self.face:
                    self.face.send_response(spoken)
                nav_coords = coords if (coords and len(coords) >= 2) else [1.25, 0.82]
                curr_x, curr_y, _ = self.bridge.get_pose()
                self.follow_drawn_path([(round(curr_x, 3), round(curr_y, 3)), (float(nav_coords[0]), float(nav_coords[1]))])
                verbatim = str(target or spoken).strip()
                self.express("LOVING", "love")
                if self.face:
                    self.face.send_response(verbatim)
                self._emotive_wiggle()
                return f"Delivered message: {verbatim}"
            if action in ("navigate_waypoint", "check_in") and coords and len(coords) >= 2:
                curr_x, curr_y, _ = self.bridge.get_pose()
                wp = [(round(curr_x, 3), round(curr_y, 3)), (float(coords[0]), float(coords[1]))]
                path_res = self.follow_drawn_path(wp)
                self._emotive_wiggle()
                return f"{spoken} ({path_res})"
            if action == "lullaby":
                self.sing_lullaby("brahms")
            elif action == "dance":
                self.dance()
            elif action == "patrol":
                self.patrol_nursery(cycles=2)
            elif action == "chat" and emotion in ("HAPPY", "LOVING"):
                self._emotive_wiggle()

            self.bridge.set_active_skill("IDLE")
            return spoken

        analysis = self.inspect_scene()
        dist = analysis.get("obstacle_distance_cm", "clear")
        return f"Room looks safe. Forward obstacle distance is {dist} cm."
