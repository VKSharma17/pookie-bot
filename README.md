# 🧸 PookieBot: Warm Embodied Home Companionship Powered by Any Spare Smartphone

> **Independently built in Bengaluru by Vinay Krishna Sharma** ([vinaykrishnasharma@gmail.com](mailto:vinaykrishnasharma@gmail.com))  
> **Live Project Site:** [https://vksharma17.github.io/pookie-bot/](https://vksharma17.github.io/pookie-bot/)

PookieBot is a **body-agnostic Physical AI home companion**. Instead of trapping a companion inside a ₹25,000–₹65,000 proprietary plastic shell that becomes e-waste when hardware ages or family needs change, PookieBot turns any **spare Android smartphone** into the robot's expressive face, ears, camera, and voice—driving a **~₹4,000 OpenBot-compatible motorized base** with deterministic safety.

---

## 🌟 Core Capabilities & Architecture

### 1. Persistent Mind, Transient Embodiment
* **3 Swappable Life-Stage Personas (`core/memory.py`):**
  * **Elder Care (Amma):** Hydration & medication check-ins, gentle speed scaling (`0.85x`), verbatim family message relays (`"Go to Amma and tell her Dinner is ready"`), and spatial Q&A.
  * **Kids & Patient Tutor (`NURSERY`):** Curious visual object exploration (`"Drive to that flower pot and tell me what it is"`), celebratory wiggles, and strict caution.
  * **Focus & Desk Buddy (`ADULT_FOCUS`):** Mindful break nudges and desk/room companion presence.
* **3-Tier Decoupled Architecture:**
  * **Tier 3 — Cognitive Mind (`core/vlm_agent.py`, `core/agent_brain.py`):** Multimodal Gemini VLM reasoning with free-tier fallback (`gemini-3.6-flash` → `3.1-flash-lite` → `3.5-flash` → offline sub-10ms OpenCV fallback), persistent family/landmark memory, Pure Pursuit path tracking, and ArUco IBVS docking.
  * **Tier 2 — Head & Mobile Web App (`web/face.html`, `web/remote.html`, `web/stage.html`):** HTML5 glowing Pixar-style animated eye canvas, Web Audio chirps, TTS speech, plus a zero-install **Mobile Caregiver Web App (`/remote.html`)** with live POV video stream, manual teleop D-Pad, 2D room mini-map, live family teaching, and "Speak Through PookieBot" remote voice broadcast.
  * **Tier 1 — Deterministic Body HAL (`core/hal.py`):** Shared `115200`-baud OpenBot serial protocol (`c<left>,<right>\n`, `s<dist_cm>\n`) bridging our calibrated **MuJoCo 4.0.1 digital twin** (`simulation/models/kinbot_home.xml`, 1.21 kg, ±0.4 Nm TT torque limit) and physical **Arduino + Cytron MDD3A + HC-SR04** hardware with local `<20 cm` emergency cutoff.

---

## 🚀 Quickstart

All commands use the project `.venv`:

### 1. Run the 12-Step Automated Integration Suite
```powershell
.\.venv\Scripts\python.exe run_pookiebot.py --test
```
Verifies clean offscreen vision, safe word-boundary `STOP` preemption (`<1 ms`), dynamic `<20 cm` ultrasonic E-STOP, closed-loop 90° turns, ArUco IBVS auto-docking, life-stage persona switching, on-the-fly family memory, landmark navigation, and Gemini VLM fallback.

### 2. Launch Full Interactive Companion + Phone Web App
```powershell
.\.venv\Scripts\python.exe run_pookiebot.py --gui --interactive
```
On startup, PookieBot prints ready-to-open URLs and auto-attempts USB `adb reverse`:
* **Desktop Stage Projector:** `http://localhost:8080/stage.html`
* **User Mobile Companion App (any phone on Wi-Fi):** `http://<LAN_IP>:8080/remote.html`
* **Mounted Robot Phone Face (`USB adb` for Mic + TTS):** `http://localhost:8080/face.html` *(or `http://<LAN_IP>:8080/face.html` over Wi-Fi)*

### 3. Generate Annotated Sim Showcase Video
```powershell
.\.venv\Scripts\python.exe simulation\record_pitch_video.py
```

---

## 📁 Repository Map

* [`run_pookiebot.py`](run_pookiebot.py) — Master launcher (MuJoCo digital twin, real serial HAL, HTTP/WebSocket bridge, auto `adb reverse`, 12-step tests)
* [`core/`](core) — `hal.py`, `agent_brain.py`, `vlm_agent.py`, `memory.py`, `path_follower.py`, `visual_servoing.py`, `face_bridge.py`, `vision.py`
* [`web/`](web) — `face.html` (animated phone face), `remote.html` (mobile caregiver teleop & teach app), `stage.html` (projector dashboard)
* [`simulation/`](simulation) — `models/kinbot_home.xml`, `models/pookiebot.xml`, `record_pitch_video.py`
* [`docs/`](docs) — `index.html` (GitHub Pages site), `HARDWARE_BOM.md`, `SYSTEM_ARCHITECTURE.md`, `OPENBOT_INTEGRATION.md`, `LEARNING_LOG_AND_GUIDE.md`
* [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md) — Timestamped development log and physics calibration reference
