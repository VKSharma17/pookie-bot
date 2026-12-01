"""
KinBot / PookieBot Face & Stage Bridge Server
=============================================
Lightweight asynchronous WebSocket + HTTP server bridging the cognitive brain
to both:
  1. web/face.html  (Expressive animated face + voice + mini-map on Android phone)
  2. web/stage.html (Live 3D MuJoCo + Onboard Camera PIP + Telemetry HUD on projector)
"""

import os
import json
import socket
import asyncio
import threading
import functools
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from typing import Optional, Callable, Any, Dict
import websockets


def get_local_ip() -> str:
    """Best-effort detection of laptop LAN IPv4 address for phone access."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class _QuietHTTPHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_web_http_server(web_dir: str, port: int = 8080) -> Optional[ThreadingHTTPServer]:
    """Serve web/ directory over HTTP in a daemon thread so phones can load face.html."""
    if not os.path.isdir(web_dir):
        return None
    handler = functools.partial(_QuietHTTPHandler, directory=web_dir)
    try:
        httpd = ThreadingHTTPServer(("0.0.0.0", port), handler)
    except OSError as e:
        print(f"[WebHTTP] Could not bind port {port}: {e}")
        return None

    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


class FaceBridgeServer:
    """Manages real-time bidirectional communication with web/face.html and web/stage.html."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8765):
        self.host = host
        self.port = port
        self.clients: Dict[Any, str] = {}  # websocket -> role ("face" or "stage")
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.server_thread: Optional[threading.Thread] = None
        self.on_touch_callback: Optional[Callable[[str], None]] = None
        self.on_command_callback: Optional[Callable[[str], Any]] = None
        self.on_path_callback: Optional[Callable[[list], Any]] = None
        self.on_obstacle_callback: Optional[Callable[[str], Any]] = None
        self.on_persona_callback: Optional[Callable[[str], Any]] = None
        self.on_teleop_callback: Optional[Callable[[str], Any]] = None
        self.on_caregiver_speak_callback: Optional[Callable[[str], Any]] = None
        self.on_teach_memory_callback: Optional[Callable[[Dict[str, Any]], Any]] = None
        self.on_state_request_callback: Optional[Callable[[], Dict[str, Any]]] = None
        self._running = False
        self._stop_async_event: Optional[asyncio.Event] = None

    def has_stage_clients(self) -> bool:
        return any(role in ("stage", "remote") for role in list(self.clients.values()))

    async def _handler(self, websocket):
        """Handle incoming client connections."""
        self.clients[websocket] = "face"
        try:
            await websocket.send(json.dumps({"type": "emotion", "emotion": "HAPPY"}))
            async for message in websocket:
                try:
                    data = json.loads(message)
                    msg_type = data.get("type")

                    if msg_type == "client_role":
                        self.clients[websocket] = str(data.get("role", "face"))
                        if self.on_state_request_callback and self.clients[websocket] in ("stage", "remote"):
                            try:
                                snap = self.on_state_request_callback()
                                await websocket.send(json.dumps({"type": "thought", "thought": {"state_snapshot": snap, "persona_display": snap.get("persona_display")}}))
                            except Exception:
                                pass

                    elif msg_type in ("voice_command", "robot_command") and self.on_command_callback:
                        cmd_text = data.get("text") or data.get("cmd") or ""
                        if cmd_text:
                            def run_cmd(text):
                                reply = self.on_command_callback(text)
                                if reply:
                                    self.send_response(str(reply))

                            threading.Thread(target=run_cmd, args=(cmd_text,), daemon=True).start()

                    elif msg_type == "teleop" and self.on_teleop_callback:
                        direction = str(data.get("dir", "stop"))
                        self.on_teleop_callback(direction)

                    elif msg_type == "caregiver_speak" and self.on_caregiver_speak_callback:
                        speech_text = str(data.get("text", "")).strip()
                        if speech_text:
                            threading.Thread(target=self.on_caregiver_speak_callback, args=(speech_text,), daemon=True).start()

                    elif msg_type == "teach_memory" and self.on_teach_memory_callback:
                        try:
                            self.on_teach_memory_callback(data)
                        except Exception:
                            pass

                    elif msg_type == "get_state" and self.on_state_request_callback:
                        try:
                            snap = self.on_state_request_callback()
                            await websocket.send(json.dumps({"type": "thought", "thought": {"state_snapshot": snap, "persona_display": snap.get("persona_display")}}))
                        except Exception:
                            pass

                    elif msg_type == "follow_path" and self.on_path_callback:
                        waypoints = data.get("waypoints", [])
                        if waypoints:
                            def run_path(pts):
                                reply = self.on_path_callback(pts)
                                if reply:
                                    self.send_response(str(reply))

                            threading.Thread(target=run_path, args=(waypoints,), daemon=True).start()

                    elif msg_type in ("drop_obstacle", "clear_obstacle") and self.on_obstacle_callback:
                        threading.Thread(
                            target=lambda action=msg_type: self._dispatch_simple(self.on_obstacle_callback, action),
                            daemon=True,
                        ).start()

                    elif msg_type == "set_persona" and self.on_persona_callback:
                        persona = str(data.get("persona", "ELDER_CARE"))
                        threading.Thread(
                            target=lambda p=persona: self._dispatch_simple(self.on_persona_callback, p),
                            daemon=True,
                        ).start()

                    elif msg_type == "tap" and self.on_touch_callback:
                        self.on_touch_callback(data.get("region", "screen"))

                except json.JSONDecodeError:
                    pass
        except Exception:
            pass
        finally:
            self.clients.pop(websocket, None)

    def _dispatch_simple(self, fn: Callable[[str], Any], arg: str):
        reply = fn(arg)
        if reply:
            self.send_response(str(reply))

    def _broadcast(self, payload: dict, role_filter: Optional[str] = None):
        """Thread-safe broadcast helper."""
        if not self.loop or not self.clients:
            return
        targets = [
            ws for ws, role in list(self.clients.items())
            if role_filter is None or role == role_filter
        ]
        if not targets:
            return
        message = json.dumps(payload)
        for ws in targets:
            try:
                asyncio.run_coroutine_threadsafe(ws.send(message), self.loop)
            except Exception:
                pass

    def set_emotion(self, emotion: str):
        self._broadcast({"type": "emotion", "emotion": emotion.upper()})

    def play_sound(self, sound_type: str):
        self._broadcast({"type": "sound", "sound": sound_type.lower()})

    def look_at(self, gaze_x: float, gaze_y: float):
        self._broadcast({"type": "gaze", "x": float(gaze_x), "y": float(gaze_y)})

    def blink(self):
        self._broadcast({"type": "blink"})

    def send_response(self, text: str):
        self._broadcast({"type": "response", "text": text})

    def broadcast_telemetry(self, telemetry: dict):
        self._broadcast({"type": "telemetry", "telemetry": telemetry})

    def broadcast_thought(self, thought: dict):
        self._broadcast({"type": "thought", "thought": thought})

    def broadcast_frames(self, overview_b64: str, eye_b64: str):
        """Stream live overview and onboard eye frames to stage and mobile remote clients."""
        if not self.loop or not self.clients:
            return
        targets = [
            ws for ws, role in list(self.clients.items())
            if role in ("stage", "remote")
        ]
        if not targets:
            return
        message = json.dumps({"type": "frames", "overview": overview_b64, "eye": eye_b64})
        for ws in targets:
            try:
                asyncio.run_coroutine_threadsafe(ws.send(message), self.loop)
            except Exception:
                pass

    def start(self):
        """Start the WebSocket server in a background daemon thread."""
        if self._running:
            return
        self._running = True

        def run_server():
            async def main():
                self.loop = asyncio.get_running_loop()
                self._stop_async_event = asyncio.Event()
                try:
                    async with websockets.serve(self._handler, self.host, self.port):
                        print(f"[FaceBridgeServer] WebSocket server listening on ws://{self.host}:{self.port}")
                        await self._stop_async_event.wait()
                except Exception as e:
                    print(f"[FaceBridgeServer] Error running server: {e}")

            try:
                asyncio.run(main())
            except Exception:
                pass

        self.server_thread = threading.Thread(target=run_server, daemon=True)
        self.server_thread.start()

    def stop(self):
        """Cleanly stop server and join background thread briefly."""
        self._running = False
        if self.loop and self._stop_async_event:
            try:
                self.loop.call_soon_threadsafe(self._stop_async_event.set)
            except Exception:
                pass
        if self.server_thread and self.server_thread.is_alive():
            self.server_thread.join(timeout=1.5)
