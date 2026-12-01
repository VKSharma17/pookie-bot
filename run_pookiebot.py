"""
PookieBot Master Unified Application
====================================
Launches the complete Physical AI ecosystem:
  1. HAL Motor & Sensor Bridge (Simulated MuJoCo or Real OpenBot Serial)
  2. Face, Stage & Mobile App WebSocket/HTTP Server
  3. Thread-safe Vision Pipeline (Offscreen MuJoCo camera or live camera stream)
  4. Embodied Agent Brain (Gemini VLM + Persistent Memory + Landmarks + Relays + <20cm E-STOP)

URLs (printed live with your LAN IP on startup):
  * Phone Face (Mounted Robot Head): http://localhost:8080/face.html (over USB adb) or http://<LAN_IP>:8080/face.html
  * Mobile Web App (Caregiver/User): http://<LAN_IP>:8080/remote.html (Phone 2 / Any mobile browser)
  * Desktop Stage Dashboard:         http://localhost:8080/stage.html
"""

import os
import sys
import glob
import shutil
import subprocess
import time
import base64
import argparse
import webbrowser
import threading
import numpy as np

from core.env_utils import load_local_env
from core.hal import get_robot_bridge
from core.face_bridge import FaceBridgeServer, start_web_http_server, get_local_ip
from core.vision import get_vision
from core.agent_brain import PookieBrain
from core.memory import CompanionMemory


def resolve_scene_path(scene_name: str) -> str:
    models_dir = os.path.join(os.path.dirname(__file__), "simulation", "models")
    if scene_name == "nursery":
        return os.path.join(models_dir, "pookiebot.xml")
    return os.path.join(models_dir, "kinbot_home.xml")


def launch_sim_environment(
    model_path: str,
    with_gui: bool = False,
    face_server: FaceBridgeServer = None,
    persona: str = "ELDER_CARE",
):
    """Initializes thread-safe MuJoCo simulation, HAL bridge, vision, and brain."""
    import mujoco
    import mujoco.viewer

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"MuJoCo model not found at {model_path}")

    sim_lock = threading.RLock()
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bridge = get_robot_bridge(mode="sim", model=model, data=data, sim_lock=sim_lock)
    vision = get_vision(mode="sim", model=model, data=data, sim_lock=sim_lock)

    memory = CompanionMemory()
    if persona:
        try:
            memory.set_persona(persona)
        except ValueError:
            pass

    def step_physics_only():
        with sim_lock:
            mujoco.mj_step(model, data)

    brain = PookieBrain(
        bridge=bridge,
        face=face_server,
        vision=vision,
        step_sim_fn=step_physics_only if not with_gui else None,
        memory=memory,
    )

    viewer_handle = None
    if with_gui:
        print("[KinBot] Launching MuJoCo 3D Physics Viewer...")

        def on_key(keycode):
            char = chr(keycode).upper() if 0 <= keycode < 256 else ""
            if char == "W":
                bridge.clear_abort()
                bridge.send_motors(155, 155)
            elif char == "S":
                bridge.clear_abort()
                bridge.send_motors(-155, -155)
            elif char == "A":
                bridge.clear_abort()
                bridge.send_motors(-135, 135)
            elif char == "D":
                bridge.clear_abort()
                bridge.send_motors(135, -135)
            elif keycode == 32:  # Space -> instant preemptive stop
                brain.execute_instruction("stop")
            elif char == "O":
                threading.Thread(target=brain.execute_instruction, args=("drop obstacle",), daemon=True).start()
            elif char == "C":
                threading.Thread(target=brain.execute_instruction, args=("clear obstacle",), daemon=True).start()
            elif char == "1":
                threading.Thread(
                    target=brain.execute_instruction,
                    args=("KinBot, go check on Mom in the living room and remind her to drink water",),
                    daemon=True,
                ).start()
            elif char == "2":
                threading.Thread(target=brain.navigate_to_target, args=("docking_station",), daemon=True).start()
            elif char == "3":
                threading.Thread(target=brain.dance, daemon=True).start()
            elif char == "4":
                threading.Thread(target=brain.patrol_nursery, daemon=True).start()

        viewer_handle = mujoco.viewer.launch_passive(model, data, key_callback=on_key)

    return model, data, sim_lock, bridge, vision, brain, viewer_handle


def run_automated_test():
    """Runs complete end-to-end KinBot / PookieBot regression & integration suite."""
    import mujoco
    print("==================================================================")
    print("       KINBOT / POOKIEBOT END-TO-END INTEGRATION TEST SUITE       ")
    print("==================================================================")

    load_local_env()
    model_path = resolve_scene_path("home")

    print("\n[Step 1] Starting FaceBridge WebSocket & HTTP Server...")
    face_server = FaceBridgeServer(port=8765)
    face_server.start()
    time.sleep(0.3)

    print("\n[Step 2] Initializing Thread-Safe MuJoCo HAL & Clean SimVision...")
    model, data, sim_lock, bridge, vision, brain, _ = launch_sim_environment(
        model_path, with_gui=False, face_server=face_server, persona="ELDER_CARE"
    )

    try:
        print("\n[Step 3] Testing Clean Offscreen Vision (no debug rangefinder laser)...")
        frame = vision.capture_frame()
        assert frame is not None and frame.shape == (480, 640, 3), f"Invalid frame shape: {frame.shape}"
        heuristics = vision.analyze_scene_heuristics()
        print(f"  -> Vision OK: {heuristics}")

        print("\n[Step 4] Testing Safe Word-Boundary NLP Dispatcher (no substring collision)...")
        # Regression test: 'stop, baby is tired' contains 'to' and 'red' — MUST halt, NOT approach red_cube!
        res_safe = brain.execute_instruction("stop, baby is tired")
        assert "halted" in res_safe.lower(), f"Unsafe substring match triggered motion: {res_safe}"
        bridge.clear_abort()

        print("\n[Step 5] Testing Life-Stage Persona Switch & Persistent Memory...")
        res_p1 = brain.switch_persona("NURSERY")
        assert brain.memory.get_persona() == "NURSERY", f"Expected NURSERY, got {brain.memory.get_persona()}"
        res_p2 = brain.switch_persona("ELDER_CARE")
        assert brain.memory.get_persona() == "ELDER_CARE"
        print(f"  -> Personas verified: {res_p1[:40]}... | {res_p2[:40]}...")

        print("\n[Step 6] Testing Dynamic Obstacle Drop & <20cm Deterministic E-STOP...")
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        bridge.clear_abort()
        assert bridge.spawn_obstacle_ahead(distance_m=0.55), "Failed to spawn dynamic_obstacle"
        ok_drive = brain.drive("forward", speed_pwm=140, duration_s=4.0)
        sonar_stop = bridge.get_sonar_distance()
        print(f"  -> Obstacle stop result: ok_drive={ok_drive}, sonar={sonar_stop*100:.1f} cm, hal={bridge.get_hal_state()}")
        assert not ok_drive and sonar_stop <= 0.22, f"Expected <20cm E-STOP, got ok={ok_drive}, sonar={sonar_stop}"
        bridge.clear_obstacle()

        print("\n[Step 7] Testing Preemptive Voice 'Stop!' During Active Pure Pursuit...")
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        bridge.clear_abort()
        t = threading.Thread(target=brain.follow_drawn_path, args=([(0.0, 0.0), (1.0, 0.0), (1.8, 0.5)],), daemon=True)
        t.start()
        time.sleep(0.15)
        t0 = time.perf_counter()
        res_stop = brain.execute_instruction("stop")
        t.join(timeout=2.0)
        preempt_ms = (time.perf_counter() - t0) * 1000
        assert not t.is_alive(), "Pure Pursuit failed to abort promptly on STOP!"
        print(f"  -> Preempted active Pure Pursuit in {preempt_ms:.1f} ms ({res_stop})")

        print("\n[Step 8] Testing Closed-Loop Square Trajectory (must NOT exit in 1 step)...")
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        res_sq = brain.drive_square(side_m=0.60)
        print(f"  -> {res_sq}")
        assert "completed" in res_sq.lower() and "in 1 steps" not in res_sq.lower(), f"Closed-loop bug: {res_sq}"

        print("\n[Step 9] Testing ArUco Auto-Docking Visual Servoing ('go back to dock')...")
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        res_dock = brain.execute_instruction("go back to dock")
        dock_sonar = bridge.get_sonar_distance()
        print(f"  -> {res_dock} (final sonar={dock_sonar*100:.1f} cm)")
        assert "docking_station" in res_dock.lower() and dock_sonar <= 0.28, f"ArUco docking failed: {res_dock}"

        print("\n[Step 10] Testing Calibrated 90-Degree Closed-Loop Turn...")
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        yaw0 = bridge.get_pose()[2]
        brain.turn("left", angle_deg=90)
        yaw1 = bridge.get_pose()[2]
        turned_deg = abs(np.degrees((yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi))
        print(f"  -> Requested 90 deg, turned {turned_deg:.1f} deg")
        assert 80.0 <= turned_deg <= 100.0, f"Turn calibration off: {turned_deg:.1f} deg"

        print("\n[Step 11] Testing Multimodal VLM + Memory Check-In ('check on Mom')...")
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        vlm_plan = brain.vlm.analyze_and_plan(
            vision.capture_frame(),
            "PookieBot, go check on Mom in the living room and remind her to drink water",
            pose=bridge.get_pose(),
            sonar_m=bridge.get_sonar_distance(),
        )
        print(f"  -> VLM ({vlm_plan.get('model_used')}, {vlm_plan.get('latency_ms')} ms): {vlm_plan.get('recommended_action')} | {vlm_plan.get('spoken_response')}")
        assert vlm_plan.get("recommended_action") in ("check_in", "navigate_waypoint", "approach_target", "inspect_landmark")

        print("\n[Step 12] Testing On-the-Fly Family Teaching, Caregiver Speak & Verbatim Offline Fallback Relay...")
        snap = brain.teach_memory({"kind": "family", "name": "Dadi", "relation": "Grandmother", "spot": "Center Table", "note": "Likes evening tea"})
        assert any(m.get("name") == "Dadi" for m in snap.get("family_members", [])), "Failed to persist new family member"
        fb_relay = brain.vlm._local_perception_fallback(
            vision.capture_frame(),
            "Go to Amma and tell her Dinner is ready on the table",
        )
        assert fb_relay.get("recommended_action") == "relay_message" and "Dinner is ready" in str(fb_relay.get("action_target"))
        fb_pot = brain.vlm._local_perception_fallback(
            vision.capture_frame(),
            "Do you see that flower pot? Drive there and tell me what it is",
        )
        assert fb_pot.get("recommended_action") == "inspect_landmark" and fb_pot.get("target_coords") == [0.52, -0.82]
        assert "Teleop forward" in brain.teleop_drive("forward")
        assert "Stopped" in brain.teleop_drive("stop")
        print("  -> Family teaching, relay parsing, landmark coords & guarded teleop verified cleanly!")
    finally:
        vision.close()
        face_server.stop()

    print("\n==================================================================")
    print("  🎉 ALL 12 POOKIEBOT TESTS PASSED WITH 100% SUCCESS!             ")
    print("==================================================================")
    return True


def _try_adb_reverse(http_port: int, ws_port: int):
    """Best-effort setup of USB adb port forwarding so phone Chrome has trusted localhost Mic/TTS."""
    adb_exe = shutil.which("adb")
    if not adb_exe:
        candidates = glob.glob(
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages", "Google.PlatformTools*", "platform-tools", "adb.exe")
        )
        if candidates:
            adb_exe = candidates[0]
    if not adb_exe:
        return "adb not found on PATH"
    try:
        devs = subprocess.run([adb_exe, "devices"], capture_output=True, text=True, timeout=2.0)
        lines = [ln.strip() for ln in devs.stdout.splitlines()[1:] if ln.strip()]
        ready_devs = [ln for ln in lines if ln.endswith("device")]
        if not ready_devs:
            if any("unauthorized" in ln for ln in lines):
                return "Phone plugged in — tap 'Allow USB Debugging' on your phone screen!"
            return "No USB-debugging Android device plugged in (LAN Wi-Fi still works fine)"
        subprocess.run([adb_exe, "reverse", f"tcp:{http_port}", f"tcp:{http_port}"], capture_output=True, timeout=2.0)
        subprocess.run([adb_exe, "reverse", f"tcp:{ws_port}", f"tcp:{ws_port}"], capture_output=True, timeout=2.0)
        return f"AUTO-LINKED USB PHONE -> open http://localhost:{http_port}/face.html on Android Chrome!"
    except Exception as e:
        return f"adb skipped ({e})"


def run_interactive_app(args):
    """Runs interactive PookieBot master application with Mobile Web App, Phone Face & Stage Dashboard."""
    import cv2

    load_local_env()
    print("==================================================================")
    print("              PookieBot • Living Physical AI Companion            ")
    print("==================================================================")

    face_server = FaceBridgeServer(port=args.ws_port)
    face_server.start()

    web_dir = os.path.join(os.path.dirname(__file__), "web")
    httpd = start_web_http_server(web_dir, port=args.http_port)
    lan_ip = get_local_ip()

    if args.mode == "sim":
        model_path = resolve_scene_path(args.scene)
        model, data, sim_lock, bridge, vision, brain, viewer = launch_sim_environment(
            model_path, with_gui=args.gui, face_server=face_server, persona=args.persona
        )
    else:
        print(f"[PookieBot] Connecting to physical hardware on {args.port}...")
        bridge = get_robot_bridge(mode="real", port=args.port)
        vision = get_vision(mode="real", source=0)
        brain = PookieBrain(bridge=bridge, face=face_server, vision=vision)
        viewer = None
        sim_lock = None

    face_server.on_command_callback = brain.execute_instruction
    face_server.on_path_callback = brain.follow_drawn_path
    face_server.on_obstacle_callback = lambda act: brain.execute_instruction(
        "drop obstacle" if act == "drop_obstacle" else "clear obstacle"
    )
    face_server.on_persona_callback = brain.switch_persona
    face_server.on_teleop_callback = brain.teleop_drive
    face_server.on_caregiver_speak_callback = brain.caregiver_speak
    face_server.on_teach_memory_callback = brain.teach_memory
    face_server.on_state_request_callback = brain.memory.get_state_snapshot

    adb_status = _try_adb_reverse(args.http_port, args.ws_port)

    print("\n[Live URLs Ready]")
    print(f"  Desktop Stage Projector    : http://localhost:{args.http_port}/stage.html")
    print(f"  Mobile App (User/Caregiver): http://{lan_ip}:{args.http_port}/remote.html  <-- Open on YOUR phone!")
    print(f"  Robot Phone Face (Wi-Fi)   : http://{lan_ip}:{args.http_port}/face.html")
    print(f"  Robot Phone Mic/Face (USB) : {adb_status}")
    print("\n[Shortcuts]")
    print("  3D Viewer : [W][A][S][D] Drive | [Space] STOP | [O] Drop Obstacle | [C] Clear | [1] Check Amma | [2] Dock")
    print("  Terminal  : Type 'go to center table', 'go to flower pot', 'go to Amma and tell her Tea is ready', 'quit'")
    print("==================================================================\n")

    if args.gui:
        target_page = "face.html" if args.face_only else "stage.html"
        webbrowser.open(f"http://localhost:{args.http_port}/{target_page}")

    stop_event = threading.Event()

    def telemetry_and_stream_loop():
        tick = 0
        overview_cam = "stage_overview" if args.scene == "home" else "third_person_view"
        while not stop_event.is_set():
            try:
                face_server.broadcast_telemetry(bridge.get_telemetry())
                if tick % 2 == 0 and face_server.has_stage_clients():
                    if args.mode == "sim":
                        ov = vision.capture_frame(camera_name=overview_cam)
                        eye = vision.capture_frame(camera_name="robot_eye_camera")
                    else:
                        eye = vision.capture_frame()
                        ov = eye
                    _, ov_buf = cv2.imencode(".jpg", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 72])
                    _, eye_buf = cv2.imencode(".jpg", cv2.cvtColor(eye, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 72])
                    face_server.broadcast_frames(
                        base64.b64encode(ov_buf).decode("ascii"),
                        base64.b64encode(eye_buf).decode("ascii"),
                    )
            except Exception:
                pass
            tick += 1
            time.sleep(0.06)

    tt = threading.Thread(target=telemetry_and_stream_loop, daemon=True)
    tt.start()

    if viewer is not None:
        def viewer_loop():
            import mujoco
            while not stop_event.is_set() and viewer.is_running():
                step_start = time.time()
                bridge.step()
                with sim_lock:
                    mujoco.mj_step(model, data)
                viewer.sync()
                elapsed = time.time() - step_start
                dt = model.opt.timestep - elapsed
                if dt > 0:
                    time.sleep(dt)

        vt = threading.Thread(target=viewer_loop, daemon=True)
        vt.start()

    try:
        while True:
            cmd = input("KinBot ❯ ")
            if not cmd or cmd.strip().lower() in ("exit", "quit", "q"):
                break
            reply = brain.execute_instruction(cmd)
            print(f"🤖 KinBot: {reply}\n")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        print("\nShutting down KinBot...")
        stop_event.set()
        bridge.request_stop()
        if hasattr(vision, "close"):
            vision.close()
        face_server.stop()
        if httpd:
            httpd.shutdown()
        print("Goodbye!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KinBot / PookieBot Physical AI Companion")
    parser.add_argument("--mode", type=str, choices=["sim", "real"], default="sim")
    parser.add_argument("--scene", type=str, choices=["home", "nursery"], default="home")
    parser.add_argument("--persona", type=str, choices=["ELDER_CARE", "NURSERY", "ADULT_FOCUS"], default="ELDER_CARE")
    parser.add_argument("--port", type=str, default="COM3", help="Serial port for real robot")
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--ws-port", type=int, default=8765)
    parser.add_argument("--gui", action="store_true", help="Launch 3D viewer and browser stage/face")
    parser.add_argument("--face-only", action="store_true", help="Open face.html instead of stage.html with --gui")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--test", action="store_true", help="Run full automated integration test suite")
    args = parser.parse_args()

    if args.test:
        run_automated_test()
    else:
        run_interactive_app(args)
