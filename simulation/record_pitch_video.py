"""
KinBot Robotics • 60-Second Proof-of-Motion Pitch Video Generator
=================================================================
Generates a tightly paced, annotated 1280x720 (30 FPS) ~50-60s showcase MP4:
  0:00–0:08  Hook: Zero-COGS Smartphone Head + OpenBot Rs 4,000 Safe Base
  0:08–0:24  Living Room Pure Pursuit Curve to Amma's Sofa (Check-In + TTS)
  0:24–0:36  Deterministic Tier-1 HAL Safety Stop (<20cm Ultrasonic Cutoff)
  0:36–0:46  Instant Voice 'STOP!' Mid-Trajectory Preemption
  0:46–0:56  Closed-Loop ArUco IBVS Auto-Dock (22cm Halt)
  0:56–1:00  Sim-to-Real Protocol & Bengaluru Closing Card
"""

import os
import sys
import math
import threading
import cv2
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.hal import SimRobotBridge
from core.vision import SimVision
from core.visual_servoing import TargetDetector, TargetType
from core.agent_brain import PookieBrain


W, H = 1280, 720
FPS = 30


def _draw_face_inset(canvas, x0, y0, w, h, emotion: str, t_sec: float):
    """Draw procedural glowing KinBot Pixar eyes matching current emotional state (BGR)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (17, 8, 5), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (248, 189, 56), 2)

    palette = {
        "HAPPY": (248, 189, 56),      # BGR cyan
        "CURIOUS": (191, 212, 45),    # BGR teal
        "LOVING": (182, 114, 244),    # BGR pink
        "SLEEPY": (248, 140, 129),    # BGR indigo
        "ALERT": (36, 191, 251),      # BGR amber
    }
    col = palette.get(emotion.upper(), (248, 189, 56))

    cx, cy = x0 + w // 2, y0 + h // 2 + 10
    blink = 0.14 if (t_sec > 0.5 and int(t_sec * 10) % 41 == 0) else 1.0
    eh = max(8, int(68 * (0.48 if emotion == "SLEEPY" else 1.0) * blink))
    ew = 46

    for side in (-1, 1):
        ex = cx + side * 48
        cv2.rectangle(canvas, (ex - ew // 2, cy - eh // 2), (ex + ew // 2, cy + eh // 2), col, -1, cv2.LINE_AA)
        if emotion == "HAPPY":
            # Soft smiling lower cheek arch
            cv2.ellipse(canvas, (ex, cy + eh // 2 + 6), (ew // 2 + 4, 16), 0, 180, 360, (17, 8, 5), -1)
        elif emotion == "LOVING":
            cv2.ellipse(canvas, (ex, cy + eh // 2 + 6), (ew // 2 + 2, 12), 0, 180, 360, (17, 8, 5), -1)
        elif emotion == "SLEEPY":
            cv2.rectangle(canvas, (ex - ew // 2 - 2, cy - eh // 2 - 2), (ex + ew // 2 + 2, cy), (17, 8, 5), -1)

    cv2.putText(canvas, f"PHONE FACE: {emotion}", (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 232, 226), 1, cv2.LINE_AA)


def _draw_minimap_inset(canvas, x0, y0, w, h, pose, path_pts):
    """Draw 2D living room mini-map with drawn path & live robot pose (BGR)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (26, 13, 9), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (105, 85, 71), 1)
    cv2.putText(canvas, "2D ROOM MINI-MAP (PURE PURSUIT)", (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 189, 56), 1, cv2.LINE_AA)

    ppm = 52.0
    ox, oy = x0 + w // 2, y0 + h // 2 + 26

    def w2c(wx, wy):
        return int(ox - wy * ppm), int(oy - wx * ppm)

    sofa = w2c(1.35, 1.45)
    dock = w2c(2.20, 0.0)
    water = w2c(0.80, 0.85)
    meds = w2c(1.55, 0.58)
    cv2.rectangle(canvas, (sofa[0] - 16, sofa[1] - 10), (sofa[0] + 16, sofa[1] + 10), (248, 189, 56), -1)
    cv2.putText(canvas, "Sofa/Amma", (sofa[0] - 28, sofa[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 232, 226), 1)
    cv2.circle(canvas, water, 5, (128, 222, 74), -1)
    cv2.putText(canvas, "Water", (water[0] - 14, water[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (208, 243, 167), 1)
    cv2.rectangle(canvas, (meds[0] - 5, meds[1] - 5), (meds[0] + 5, meds[1] + 5), (68, 68, 239), -1)
    cv2.putText(canvas, "Meds", (meds[0] - 12, meds[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (202, 202, 254), 1)
    cv2.rectangle(canvas, (dock[0] - 10, dock[1] - 6), (dock[0] + 10, dock[1] + 6), (252, 250, 248), -1)
    cv2.putText(canvas, "Dock", (dock[0] - 12, dock[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 232, 226), 1)

    if path_pts and len(path_pts) >= 2:
        pts_px = [w2c(px, py) for px, py in path_pts]
        for i in range(len(pts_px) - 1):
            cv2.line(canvas, pts_px[i], pts_px[i + 1], (128, 222, 74), 2, cv2.LINE_AA)

    bx, by = w2c(pose[0], pose[1])
    cv2.circle(canvas, (bx, by), 7, (248, 189, 56), -1)
    hx = int(bx - math.sin(pose[2]) * 14)
    hy = int(by - math.cos(pose[2]) * 14)
    cv2.line(canvas, (bx, by), (hx, hy), (255, 255, 255), 2, cv2.LINE_AA)


def _compose_frame(overview_bgr, eye_bgr, tel: dict, emotion: str, chapter: str, subtitle: str, path_pts, t_sec: float, aruco_det=None):
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:] = (25, 15, 11)  # Deep navy BGR

    cv2.rectangle(frame, (0, 0), (W, 50), (42, 23, 15), -1)
    cv2.putText(frame, "KinBot Robotics  |  Proof of Motion", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (252, 250, 248), 2, cv2.LINE_AA)
    cv2.putText(frame, chapter, (500, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (248, 189, 56), 2, cv2.LINE_AA)

    ov_resized = cv2.resize(overview_bgr, (864, 540))
    frame[62:602, 16:880] = ov_resized
    cv2.rectangle(frame, (16, 62), (880, 602), (85, 65, 51), 2)

    eye_annotated = eye_bgr.copy()
    if aruco_det and aruco_det.get("found"):
        x, y, bw, bh = aruco_det["bbox"]
        cv2.rectangle(eye_annotated, (x, y), (x + bw, y + bh), (128, 222, 74), 3)
        cv2.putText(eye_annotated, f"ArUco ID:{aruco_det.get('marker_id',0)} err={aruco_det['error_x']:+.2f}", (max(8, x - 20), max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (128, 222, 74), 2)
    pip = cv2.resize(eye_annotated, (240, 180))
    frame[412:592, 630:870] = pip
    cv2.rectangle(frame, (630, 412), (870, 592), (248, 189, 56), 2)
    cv2.rectangle(frame, (632, 414), (805, 434), (25, 15, 11), -1)
    cv2.putText(frame, "PHONE CAMERA (IBVS)", (636, 429), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (248, 189, 56), 1, cv2.LINE_AA)

    _draw_face_inset(frame, 894, 62, 370, 210, emotion, t_sec)
    _draw_minimap_inset(frame, 894, 286, 370, 316, tel["pose"], path_pts)

    hal = tel.get("hal_state", "SAFE")
    hal_bg = (30, 30, 175) if hal != "SAFE" else (35, 60, 20)
    cv2.rectangle(frame, (16, 612), (1264, 708), (42, 23, 15), -1)
    cv2.rectangle(frame, (16, 612), (560, 654), hal_bg, -1)
    telemetry_line = f"TX: {tel['tx_packet']}  |  RX: {tel['rx_packet']}  |  HAL: {hal}  |  SKILL: {tel['active_skill']}"
    cv2.putText(frame, telemetry_line, (28, 639), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (252, 250, 248), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (28, 686), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 218, 148), 1, cv2.LINE_AA)
    return frame


def record_pitch_video(output_mp4: str = "kinbot_pitch_60s.mp4"):
    model_path = os.path.join(os.path.dirname(__file__), "models", "kinbot_home.xml")
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    sim_lock = threading.RLock()
    bridge = SimRobotBridge(model, data, sim_lock=sim_lock)
    vision = SimVision(model, data, camera_name="robot_eye_camera", sim_lock=sim_lock)
    detector = TargetDetector()

    def step_physics_only():
        with sim_lock:
            mujoco.mj_step(model, data)

    brain = PookieBrain(bridge=bridge, vision=vision, step_sim_fn=step_physics_only)

    frames = []
    state = {
        "chapter": "1/5: ZERO-COGS SMARTPHONE HEAD",
        "subtitle": "Spare Android Phone (Face/Voice/Cam) + Rs 4,000 OpenBot Safe Base",
        "path_pts": [],
        "steps": 0,
        "abort_at_step": None,
    }

    def render_current_frame():
        ov = cv2.cvtColor(vision.capture_frame(camera_name="stage_overview"), cv2.COLOR_RGB2BGR)
        eye_rgb = vision.capture_frame(camera_name="robot_eye_camera")
        eye = cv2.cvtColor(eye_rgb, cv2.COLOR_RGB2BGR)
        aruco = detector.detect(eye_rgb, TargetType.DOCKING_STATION)
        tel = bridge.get_telemetry()
        return _compose_frame(
            ov, eye, tel, brain.current_emotion, state["chapter"], state["subtitle"],
            state["path_pts"], len(frames) / FPS, aruco_det=aruco
        )

    def hold_seconds(sec: float):
        n = max(1, int(sec * FPS))
        base = render_current_frame()
        for i in range(n):
            # Animate blink subtly during holds
            frames.append(base)

    def capture_hook():
        with sim_lock:
            mujoco.mj_step(model, data)
        state["steps"] += 1
        if state["abort_at_step"] is not None and state["steps"] >= state["abort_at_step"]:
            state["abort_at_step"] = None
            brain.execute_instruction("stop")
        if state["steps"] % 7 == 0:
            frames.append(render_current_frame())

    brain.step_sim_fn = capture_hook
    brain.servoing.step_sim_fn = capture_hook
    brain.pursuit.step_sim_fn = capture_hook

    # 1. Hook (~6s)
    brain.express("HAPPY", "happy")
    hold_seconds(6.0)

    # 2. Living room Pure Pursuit curve to Amma's sofa (~15s)
    state["chapter"] = "2/5: PURE PURSUIT CHECK-IN (AMMA)"
    state["subtitle"] = "Voice: 'Check on Mom in the living room & remind her to drink water'"
    sofa_path = [(0.0, 0.0), (0.40, 0.12), (0.85, 0.35), (1.15, 0.65), (1.25, 0.82)]
    state["path_pts"] = sofa_path
    res_sofa = brain.follow_drawn_path(sofa_path)
    assert "completed" in res_sofa.lower(), f"Sofa path did not complete cleanly: {res_sofa}"
    brain.express("LOVING", "love")
    state["subtitle"] = "TTS: 'Hi Amma -- time for a sip of water and a quick hello from Rahul!'"
    hold_seconds(4.5)

    # 3. Deterministic <20cm E-STOP (~11s)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    bridge.clear_abort()
    state["path_pts"] = []
    state["chapter"] = "3/5: DETERMINISTIC HAL SAFETY (<20cm E-STOP)"
    state["subtitle"] = "Obstacle spawned ahead -> Local Tier-1 HAL cuts PWM at <20cm"
    bridge.spawn_obstacle_ahead(distance_m=0.62)
    hold_seconds(1.5)
    brain.drive("forward", speed_pwm=140, duration_s=4.0)
    hold_seconds(4.5)

    # 4. Preemptive Voice STOP (~9s)
    bridge.clear_obstacle()
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    bridge.clear_abort()
    state["chapter"] = "4/5: VOICE 'STOP!' MID-MOTION PREEMPTION"
    state["subtitle"] = "Active Pure Pursuit trajectory preempted instantly on 'Stop!'"
    long_path = [(0.0, 0.0), (0.6, 0.0), (1.3, 0.2)]
    state["path_pts"] = long_path
    state["abort_at_step"] = state["steps"] + 260  # 1.3s into motion
    brain.follow_drawn_path(long_path)
    hold_seconds(4.0)

    # 5. Closed-loop ArUco Visual Servoing Auto-Dock (~14s)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    bridge.clear_abort()
    state["path_pts"] = []
    state["chapter"] = "5/5: CLOSED-LOOP ArUco IBVS AUTO-DOCK"
    state["subtitle"] = "Voice: 'Go back to your dock' -> Phone cam locks ArUco tag, stops at 22cm"
    brain.navigate_to_target("docking_station", stop_dist_m=0.22)
    brain.express("SLEEPY", "love")
    state["subtitle"] = "SimRobotBridge <-> RealRobotBridge (115200 OpenBot) | KinBot Bengaluru"
    hold_seconds(5.5)

    vision.close()

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), output_mp4)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, FPS, (W, H))
    for f in frames:
        out.write(f)
    out.release()
    print(f"[KinBot Pitch Video] Recorded {len(frames)} frames ({len(frames)/FPS:.1f}s @ {FPS}fps) -> {out_path}")
    return out_path


if __name__ == "__main__":
    record_pitch_video()
