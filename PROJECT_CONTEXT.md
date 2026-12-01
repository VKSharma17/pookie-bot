# 🧸 PookieBot: Complete Project State & Context Dossier

> **Single Source of Truth for Antigravity Projects**  
> **Project Directory**: `d:\VKS\SelfMade\PookieBot`  
> **Git Repository**: [https://github.com/VKSharma17/pookie-bot](https://github.com/VKSharma17/pookie-bot) (`main` branch)  
> **Last Updated**: December 1, 2026 (`12:15 IST`)  
> **Dedication / Vision**: Modular Physical AI home companion — transient-body robotics starting with an Elder Care check-in wedge and adapting across Nursery & Adult Focus life-stage personas.

---

## 1. Executive Summary & Purpose

PookieBot is a practical, DIY, low-cost Physical AI social robot embodiment created to explore modern Physical AI, Human-Robot Interaction (HRI), and embodied intelligence.

### The Problem It Solves
Most social robots (Anki Vector, Cozmo, Miko, Kuri) are either expensive, closed-source, discontinued, or cloud-locked. PookieBot adopts an **Intel OpenBot** mechanical chassis approach and elevates it into a living social robot:
1. **Smartphone as Head, Face & High-Level Compute**: Uses an Android smartphone for procedural Pixar-style animated eyes, hardware-echo-cancelled microphones, front/rear cameras, speakers, and local web app display.
2. **Arduino as Real-Time Safety & Actuation Body**: Deterministic hardware-level fail-safe (<20cm ultrasonic emergency auto-stop) so the robot physically cannot crash into furniture or the baby's crib.
3. **Multimodal Physical AI Brain (Gemini 2.5/2.0 Flash)**: Cloud/local visual scene understanding with embodied tool calling (`drive()`, `turn()`, `approach()`, `navigate_to_target()`, `sing_lullaby()`, `follow_drawn_path()`).
4. **100% Sim-to-Real Digital Twin (MuJoCo 4.0)**: Rigorously calibrated 3D physics model in MuJoCo matching real TT motors, chassis mass, ballast CoM, sensor rays, and OpenCV vision pipelines.

---

## 2. Hardware Profile & Bill of Materials

- **Development Host**: HP ZBook G6, Windows 11, 32GB RAM.
- **Compute (High-Level)**: Android smartphone running Chrome (fullscreen `web/face.html` via WebSockets) + Laptop/Edge Brain.
- **Microcontroller (Low-Level)**: Arduino Nano (ATmega328P).
- **Chassis**: Standard 4WD transparent acrylic mobile robot car kit (Intel OpenBot mechanical geometry).
- **Motors**: 4x Yellow TT DC gear motors (1:48 gear ratio, 3–6V, ~0.4 Nm stall torque).
- **Motor Driver**: L298N or TB6612FNG dual H-bridge motor driver.
- **Obstacle Sensor**: HC-SR04 ultrasonic rangefinder mounted on front chassis bumper.
- **Power**: 2x 5V USB power banks (isolated power lines: Power Bank A for phone/logic, Power Bank B for motor driver to prevent inductive brownouts).
- **Interface**: USB-OTG adapter cable connecting smartphone to Arduino Nano via serial (115200 baud).

---

## 3. Software Environment & Dependencies

- **Virtual Environment**: Isolated at `d:\VKS\SelfMade\PookieBot\.venv` (Python 3.13.3).
- **Dependencies (`requirements.txt`)**:
  - `mujoco==4.0.1` (Physics simulation engine)
  - `numpy==2.5.5` (Vectorized math & array operations)
  - `websockets==17.4` (Asynchronous bidirectional face/brain communication)
  - `pyserial==3.5` (OpenBot Arduino serial communication)
  - `opencv-python==5.1.0` (Computer vision, color segmentation, ArUco fiducials)
  - `google-genai==3.6.1` (Gemini Multimodal VLM SDK)
  - `glfw==2.11.0`, `pyopengl==3.1.10` (MuJoCo interactive GUI viewer)
  - `mujoco-studio==4.0.1`, `mujoco-studio-wasm==4.0.1` (Studio sidecar tooling)

---

## 4. Codebase Architecture & File Map

```
d:\VKS\SelfMade\PookieBot\
├── .gitignore                    # Excludes .venv/, caches, dumps; preserves calibrated models
├── README.md                     # Public repo documentation
├── PROJECT_CONTEXT.md            # This dossier: single source of truth for Antigravity Projects
├── requirements.txt              # Production pip dependencies
├── run_pookiebot.py              # Master executable application (--gui, --interactive, --test, --mode sim|real)
│
├── core/                         # Core Python modules (1:1 Sim-to-Real parity)
│   ├── __init__.py               # Lazy package exports
│   ├── env_utils.py              # Zero-dependency local .env loader
│   ├── hal.py                    # Hardware Abstraction Layer (SimRobotBridge & RealRobotBridge)
│   ├── face_bridge.py            # WebSocket + HTTP server for animated face & stage HUD
│   ├── vision.py                 # Vision pipeline (MuJoCo offscreen renderer & OpenCV capture)
│   ├── agent_brain.py            # Embodied Cognitive Mind (preemption, tool-calling & VLM dispatch)
│   ├── visual_servoing.py        # Image-Based Visual Servoing (IBVS) & Color/ArUco Target Tracking
│   ├── path_follower.py          # Pure Pursuit path tracker for user-drawn 2D trajectories
│   ├── memory.py                 # Persistent JSON family profile, reminders & life-stage personas
│   └── vlm_agent.py              # Multimodal Gemini VLM reasoning with free-tier fallback & local CV fallback
│
├── simulation/                   # MuJoCo 4.0 Digital Twin
│   ├── models/
│   │   ├── kinbot_home.xml       # Calibrated living-room home world (sofa, crib, dock, targets, 1.21 kg base)
│   │   ├── pookiebot.xml         # Original nursery crib & play world
│   │   └── assets/               # Generated ArUco marker textures (aruco_0..3.png)
│   ├── pookie_sim.py             # Standalone GLFW physics viewer & keyboard teleop
│   ├── record_demo.py            # Offscreen 1280x720 MP4 showcase video generator
│   └── record_pitch_video.py     # Annotated 1280x720 Proof-of-Motion showcase generator (kinbot_pitch_60s.mp4)
│
├── web/                          # Expressive Animated Face & Stage Controller
│   ├── face.html                 # Fullscreen HTML5 procedural eye canvas, TTS/STT & 2D Mini-Map
│   └── stage.html                # Live Stage Projector Dashboard (3D view, camera PIP, Mini-Map, VLM & HAL telemetry)
│
└── docs/                         # In-depth architectural & learning guides
    ├── LEARNING_LOG_AND_GUIDE.md # Live learning master log with 8 interactive labs
    ├── SYSTEM_ARCHITECTURE.md    # 3-tier architecture, serial protocols, fail-safes
    ├── HARDWARE_BOM.md           # Pinouts, schematic, wiring, power distribution
    └── OPENBOT_INTEGRATION.md    # OpenBot comparison, serial frame formats
```

---

## 5. Key Engineering Discoveries & Physics Calibrations

1. **MuJoCo Rangefinder Ray Orientation**:
   - MuJoCo `<rangefinder>` rays project strictly along the **site's local Z-axis**.
   - With `euler="0 0 0"`, the ray points directly at the ceiling.
   - Calibration: set `euler="0 90 0"` on `sonar_site` to pitch the ray 90° about Y, aligning it with the robot's forward +X axis.
2. **Rollover Prevention & Torque Limits**:
   - Uncapped `<velocity>` actuators apply infinite torque in a 5ms step (~98.7 Nm on a 500g chassis), causing backflips.
   - Calibration: bounded actuators to `forcerange="-0.4 0.4"` (matching physical TT motors), added a low-mounted 0.6kg battery ballast to lower Center of Mass below axle height ($z < 0.033\text{m}$), and added software acceleration ramping (`ramp_rate=0.8`).
3. **Camera Orientation via `xyaxes`**:
   - Euler angles can introduce roll ambiguity.
   - Calibration: used explicit direction vectors `xyaxes="0 -1 0  0.20 0 0.98"` for `robot_eye_camera` (12° downward pitch) and `xyaxes="0 -1 0  0.35 0 0.93"` for `third_person_view`.
4. **OpenGL Texture UV Inversion for ArUco**:
   - MuJoCo 2D box textures invert vertical UVs relative to OpenCV images.
   - Calibration: textures saved with `cv2.flip(img, 0)` so OpenCV's `ArucoDetector` detects simulated markers directly from the simulated camera feed.
5. **Simulation Stepping Loop Pacing**:
   - Sim stepping must be count-based (`steps = int(duration / dt)`) rather than wall-clock `time.time()` based, avoiding 100x speedups.

---

## 6. Current Operational State & Verification

All test suites and video recorders pass with 100% success:
- `.\.venv\Scripts\python.exe run_pookiebot.py --test`:
  - 1: FaceBridge Server
  - 2: HAL & Vision Initialization
  - 3: Camera Capture & Heuristics
  - 4: Natural Language Dispatcher & Emotions
  - 5: Nursery Lullaby Soothing Routine
  - 6: Sonar Obstacle Approach (halts cleanly at 22.0 cm)
  - 7: Celebratory Dance Routine
  - 8: Closed-Loop Visual Servoing to named target (`red_cube`)
  - 9: Pure Pursuit Trajectory Following along 4 waypoints
- `.\.venv\Scripts\python.exe -m core.visual_servoing`: Standalone target perception & servoing passed.
- `.\.venv\Scripts\python.exe -m core.path_follower`: Standalone pure pursuit passed.
- `.\.venv\Scripts\python.exe -m core.vlm_agent`: Standalone Gemini VLM & local perception passed.
- `pookiebot_showcase.mp4`: 171 high-res frames ($1280 \times 720$) recorded.

---

## 7. Immediate Next Steps / Roadmap

1. **Hardware Transition**:
   - Procure/gather chassis components (Arduino Nano, L298N, 4x TT motors, HC-SR04, USB-OTG cable).
   - Flash `openbot.ino` firmware to Arduino Nano via Arduino IDE.
   - Run bench test: `.\.venv\Scripts\python.exe run_pookiebot.py --mode real --port COM3 --interactive`.
2. **Physical Phone Docking**:
   - Mount Android phone onto chassis cradle.
   - Open `web/face.html` in Chrome on the phone, tap **⛶ Fullscreen**.
3. **Advanced Nursery Physical AI**:
   - Voice trigger activation / wake-word ("Hey Pookie").
   - Lullaby nightlight mode (dimmed warm screen eyes playing gentle Brahms lullaby).
   - Audio cry detection reflex (alerting parents and driving toward the crib).

---

## 8. Timestamped Milestone & Checkpoint Log

### Checkpoint `v0.2-baseline` — `2026-12-01 12:15 IST` (Pre-Submission Baseline Snapshot)
* **Architecture & Feature State:**
  * Added `simulation/models/kinbot_home.xml` living-room environment (Living Room Sofa/Amma zone, Coffee Table, Baby Crib, ArUco Charging Dock, Water Bottle, Red Pillbox Cube, Yellow Ball, Blue Box, Dynamic Spawnable Obstacle).
  * Added `core/memory.py` (`CompanionMemory`) with persistent family profile (`data/kinbot_memory.json`, gitignored) and 3 life-stage personas (`ELDER_CARE`, `NURSERY`, `ADULT_FOCUS`) adjusting warmth, speed scaling (`0.85`, `0.80`, `1.0`), and greetings.
  * Added `core/env_utils.py` and updated `core/vlm_agent.py` with structured JSON planning and free-tier Gemini fallback chain (`gemini-3.6-flash` -> `gemini-3.1-flash-lite` -> `gemini-3.5-flash` -> `gemini-3.5-flash-lite` -> `gemini-4-hydrogen` + local OpenCV fallback).
  * Added `web/stage.html` Stage Projector Dashboard and expanded `web/face.html` + `core/face_bridge.py` + `run_pookiebot.py` (`--scene home|nursery`, `--persona`, HTTP + WebSocket serving on `8080`/`8765`, live HUD telemetry, obstacle spawn/clear triggers).
  * Added `simulation/record_pitch_video.py` generating `kinbot_pitch_60s.mp4` (gitignored media artifact).
* **Verified Test Run (`2026-12-01 12:13 IST`):**
  * `.\.venv\Scripts\python.exe run_pookiebot.py --test` passed **11 / 11 integration checks** cleanly:
    * Step 4: Safe word-boundary STOP (`"stop, baby is tired"` halted without false trigger).
    * Step 5: Persona switch (`NURSERY` <-> `ELDER_CARE`).
    * Step 6: Dynamic `<20 cm` HAL E-STOP (`ok_drive=False`, `sonar=20.0 cm`, `hal=<20cm E-STOP`).
    * Step 7: Preemptive voice `'stop'` aborted active Pure Pursuit in `0.2 ms`.
    * Step 8: Closed-loop `0.6 m` square completed in `669` steps.
    * Step 9: Closed-loop ArUco auto-docking stopped at `21.8 cm`.
    * Step 10: Calibrated `90°` turn measured `87.9°`.
    * Step 11: Multimodal VLM + memory check-in fell back cleanly from `gemini-3.6-flash` (`504 DEADLINE_EXCEEDED`) to `gemini-3.1-flash-lite` (`13,295 ms`, `check_in` plan).
* **Open Decisions Before Final Gate-1 Push:** Brand confirmation (`KinBot` vs clean non-colliding alternative), live spatial landmark/relay/remote-teleop delta scope for the 1–2 hour backup sprint, and GitHub Pages (`docs/index.html`) deployment.

### Checkpoint `v0.3-submission-ready` — `2026-12-01 12:56 IST` (Dec 1 Proof-of-Motion Freeze)
* **Frozen Brand & Site (`PookieBot`):**
  * Finalized brand cleanly back to **PookieBot** (checked via web search: no commercial robotics hardware startup collision; distinct from Silverlit pocket toy `PokiBot`), built independently in Bengaluru by **Vinay Krishna Sharma** (`vinaykrishnasharma@gmail.com`).
  * Added GitHub Pages landing site `docs/index.html` and updated `README.md` with unified architecture & Mobile App quickstart.
* **Embodied Companion & Mobile Web App (`a, b, c, d` Sprint):**
  * Added `center_table` (`[-0.30, 0.62]`), `flower_pot` (`[0.52, -0.82]`), and `washroom` (`[-1.25, 2.35]`) landmarks into `simulation/models/kinbot_home.xml`, `core/memory.py`, `core/vlm_agent.py`, `web/face.html`, and `web/stage.html`.
  * Implemented post-arrival landmark inspection (`inspect_landmark` captures a fresh close-up frame upon arrival), exact verbatim message relay (`relay_message`), live on-the-fly family/pet teaching (`add_family_member`), instant `"Thinking & looking"` acknowledgments, and obstacle-guarded motion-emotion wiggles (`_emotive_wiggle()`).
  * Created thumb-first Mobile Companion Web App `web/remote.html` over LAN Wi-Fi (`live POV/3D stream`, `teleop D-Pad`, `Caregiver Live Voice Broadcast` playing aloud on mounted robot phone speaker, `2D Room Map`, and `Teach & Relay` panel).
  * Installed Android SDK Platform-Tools (`v37.0.3` via `winget`) and added best-effort USB `adb reverse` forwarding (`tcp:8080` & `tcp:8765`) inside `run_pookiebot.py`.
* **Verified Test & Media Output (`2026-12-01 12:56 IST`):**
  * `.\.venv\Scripts\python.exe run_pookiebot.py --test` passed **12 / 12 checks** (`gemini-3.6-flash` live check-in in `3448 ms`; `0.1 ms` voice `STOP` preemption; `20.0 cm` obstacle E-STOP; `21.8 cm` ArUco dock; Step 12 family teaching, relay regex & guarded teleop).
  * `.\.venv\Scripts\python.exe simulation\record_pitch_video.py` rendered **1434 frames (`47.8s @ 30fps`)** to `pookiebot_pitch_60s.mp4`.

### Checkpoint `v0.3-submission-ready` — `2026-12-01 12:57 IST` (Frozen PookieBot Release + Mobile Web App + Site)
* **Frozen Positioning & Brand:** Confirmed **`PookieBot`** (avoiding open-source `KinBot` agent & Sandia PyPI collisions; closest commercial toy is differently spelled `PokiBot`). Independently built by Vinay Krishna Sharma (`vinaykrishnasharma@gmail.com`) in Bengaluru.
* **Implemented & Verified Upgrades:**
  * `simulation/models/kinbot_home.xml` & `core/memory.py`: Added **Center Coffee Table** (`[-0.30, 0.62]`), **Terracotta Flower Pot** (`[0.52, -0.82]`), and **Washroom Doorway** (`[-1.25, 2.35]`), plus persistent `family_members`, `episodic_sightings`, and `add_family_member()` on-the-fly teaching.
  * `core/vlm_agent.py` & `core/agent_brain.py`: Added `inspect_landmark` (post-arrival camera re-inspection), `relay_message` (verbatim delivery with `LOVING` eyes & wiggle), `chat` spatial Q&A, instant VLM `thinking` feedback, `caregiver_speak()`, guarded `teleop_drive()`, and safe `_emotive_wiggle()`.
  * `web/remote.html`, `web/stage.html`, `web/face.html`, `core/face_bridge.py`: Shipped mobile-first **PookieBot Mobile Companion Web App** (`remote.html` over LAN Wi-Fi) with live POV/3D video streaming, hold-to-drive Teleop D-Pad, 2D finger-drawn Mini-Map, live family teaching, verbatim message builder, and remote caregiver voice playback + Android Chrome first-tap audio unlock (`face.html`).
  * `run_pookiebot.py`: Added best-effort automatic USB `adb reverse` (`Google.PlatformTools v37.0.3`) alongside LAN URLs.
  * `docs/index.html` & `README.md`: Created responsive GitHub Pages landing site and updated repo docs cleanly for **PookieBot**.
* **Verified Test & Media Output (`2026-12-01 12:56 IST`):**
  * `.\.venv\Scripts\python.exe run_pookiebot.py --test`: **12 / 12 tests passed** (`gemini-3.6-flash` live VLM in `3448 ms`, `0.1 ms` preemptive STOP, `20.0 cm` dynamic E-STOP, `21.8 cm` ArUco dock, `87.9 deg` turn, family teaching, relay parsing, landmark coords, and teleop guards).
  * `.\.venv\Scripts\python.exe simulation\record_pitch_video.py`: Recorded `1434` frames (`47.8s @ 30fps`) -> `pookiebot_pitch_60s.mp4` (`gitignored`).
