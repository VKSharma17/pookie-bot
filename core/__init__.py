"""
KinBot / PookieBot Core Architecture Package
============================================
Modular, plug-and-play components for the KinBot / PookieBot Physical AI companion:
- HAL (Hardware Abstraction Layer for 100% Sim-to-Real parity)
- Face Bridge (WebSocket + HTTP communication to animated HTML5 face & stage HUD)
- Vision Pipeline (Thread-safe MuJoCo offscreen rendering & camera stream)
- Agent Brain (Embodied Multimodal Physical AI with tool calling & preemption)
- Memory (Persistent life-stage persona & family context)
"""

import importlib

_EXPORTS = {
    "BaseRobotBridge": ".hal",
    "SimRobotBridge": ".hal",
    "RealRobotBridge": ".hal",
    "get_robot_bridge": ".hal",
    "FaceBridgeServer": ".face_bridge",
    "start_web_http_server": ".face_bridge",
    "get_local_ip": ".face_bridge",
    "BaseVision": ".vision",
    "SimVision": ".vision",
    "RealVision": ".vision",
    "get_vision": ".vision",
    "PookieBrain": ".agent_brain",
    "TargetDetector": ".visual_servoing",
    "TargetType": ".visual_servoing",
    "VisualServoingController": ".visual_servoing",
    "PurePursuitController": ".path_follower",
    "VLMAgent": ".vlm_agent",
    "CompanionMemory": ".memory",
    "PERSONA_CONFIGS": ".memory",
    "load_local_env": ".env_utils",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
