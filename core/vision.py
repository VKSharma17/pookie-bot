"""
KinBot / PookieBot Vision Pipeline
==================================
Provides seamless Sim-to-Real visual perception:
  1. 'sim'  mode: Thread-safe offscreen RGB rendering from MuJoCo cameras.
  2. 'real' mode: Streams low-latency live frames from phone webcam via OpenCV.
"""

import os
import atexit
import weakref
import threading
from concurrent.futures import ThreadPoolExecutor
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import numpy as np


class BaseVision(ABC):
    """Abstract vision sensor interface."""

    @abstractmethod
    def capture_frame(self, camera_name: Optional[str] = None) -> np.ndarray:
        """Capture and return current RGB frame as (H, W, 3) uint8 numpy array."""
        pass

    def save_frame(self, filepath: str, camera_name: Optional[str] = None) -> bool:
        """Save captured frame to disk."""
        import cv2
        frame_rgb = self.capture_frame(camera_name=camera_name)
        if frame_rgb is None or frame_rgb.size == 0:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        return cv2.imwrite(filepath, frame_bgr)

    def analyze_scene_heuristics(self) -> Dict[str, Any]:
        """
        Lightweight visual scene heuristics (brightness, dominant color, activity)
        used for quick reflex decisions before invoking heavy VLM queries.
        """
        frame = self.capture_frame()
        if frame is None:
            return {"status": "no_frame"}

        avg_brightness = float(np.mean(frame))
        r_mean = float(np.mean(frame[:, :, 0]))
        g_mean = float(np.mean(frame[:, :, 1]))
        b_mean = float(np.mean(frame[:, :, 2]))

        is_dark = avg_brightness < 40.0
        is_warm = r_mean > b_mean * 1.2

        return {
            "status": "ok",
            "brightness": round(avg_brightness, 1),
            "is_dark": is_dark,
            "is_warm_light": is_warm,
            "mean_rgb": [round(r_mean, 1), round(g_mean, 1), round(b_mean, 1)],
        }


class SimVision(BaseVision):
    """
    Thread-safe MuJoCo offscreen vision pipeline.
    Renders on a dedicated single-thread executor that owns the OpenGL context,
    copies physics state under sim_lock, and disables debug ray overlays so
    simulated frames match a physical phone camera.
    """

    def __init__(
        self,
        model,
        data,
        camera_name: str = "robot_eye_camera",
        width: int = 640,
        height: int = 480,
        sim_lock: Optional[threading.RLock] = None,
    ):
        import mujoco
        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.sim_lock = sim_lock or threading.RLock()

        # Scratch MjData for lock-free offscreen scene updates
        self._render_data = mujoco.MjData(model)
        self._renderer = None
        self._scene_option = mujoco.MjvOption()
        self._scene_option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim_gl")
        self._closed = False
        ref = weakref.ref(self)
        atexit.register(lambda: ref() and ref().close())

    def _ensure_renderer(self):
        if self._renderer is None:
            self._renderer = self.mujoco.Renderer(self.model, height=self.height, width=self.width)

    def _render_on_gl_thread(self, cam: str) -> np.ndarray:
        self._ensure_renderer()
        with self.sim_lock:
            self._render_data.qpos[:] = self.data.qpos
            self._render_data.qvel[:] = self.data.qvel
            if self.model.nmocap > 0:
                self._render_data.mocap_pos[:] = self.data.mocap_pos
                self._render_data.mocap_quat[:] = self.data.mocap_quat
            self._render_data.time = self.data.time
        self.mujoco.mj_forward(self.model, self._render_data)
        self._renderer.update_scene(self._render_data, camera=cam, scene_option=self._scene_option)
        return self._renderer.render().copy()

    def capture_frame(self, camera_name: Optional[str] = None) -> np.ndarray:
        """Render clean offscreen frame from requested or default camera."""
        cam = camera_name or self.camera_name
        future = self._executor.submit(self._render_on_gl_thread, cam)
        return future.result()

    def _close_on_gl_thread(self):
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def close(self):
        """Shut down renderer on its owning GL thread, then close worker pool."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if self._executor:
            try:
                self._executor.submit(self._close_on_gl_thread).result(timeout=2.0)
            except Exception:
                pass
            self._executor.shutdown(wait=True)
            self._executor = None


class RealVision(BaseVision):
    """
    Physical robot vision capturing low-latency frames from smartphone stream or USB webcam.
    """

    def __init__(self, source: Any = 0, width: int = 640, height: int = 480):
        import cv2
        self.source = source
        self._lock = threading.Lock()
        self.cap = cv2.VideoCapture(source)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def capture_frame(self, camera_name: Optional[str] = None) -> Optional[np.ndarray]:
        """Flush buffered frames and return latest RGB frame."""
        import cv2
        with self._lock:
            if not self.cap or not self.cap.isOpened():
                return None
            # Drain buffered frames to prevent visual servoing latency
            self.cap.grab()
            ret, frame_bgr = self.cap.retrieve()
            if not ret:
                return None
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def release(self):
        with self._lock:
            if self.cap and self.cap.is_open() if hasattr(self.cap, "is_open") else self.cap and self.cap.isOpened():
                self.cap.release()


def get_vision(mode: str = "sim", **kwargs) -> BaseVision:
    """Factory helper to obtain either SimVision or RealVision."""
    if mode.lower() == "sim":
        return SimVision(**kwargs)
    elif mode.lower() == "real":
        return RealVision(**kwargs)
    else:
        raise ValueError(f"Unknown vision mode: '{mode}'")
