"""
PookieBot Multimodal Vision-Language Model (VLM) Agent
======================================================
Connects simulated or physical camera frames, persistent memory, and spatial room
landmarks to Gemini 3.x / 4.x Multimodal models with:
  1. Automatic .env loading & quota/availability-aware model fallback chain.
  2. Strict JSON response schema for grounded Physical AI skills, landmark
     inspection, exact family message relay, and bubbly conversational chat.
  3. Life-stage persona & persistent family/landmark memory injection.
  4. Sub-10ms deterministic local perception fallback when offline.
"""

import os
import re
import json
import time
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import cv2

from .env_utils import load_local_env
from .visual_servoing import TargetDetector, TargetType
from .memory import CompanionMemory


DEFAULT_MODEL_CHAIN = [
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]


RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "scene_description": {"type": "STRING"},
        "detected_objects": {"type": "ARRAY", "items": {"type": "STRING"}},
        "recommended_action": {
            "type": "STRING",
            "enum": [
                "navigate_waypoint",
                "inspect_landmark",
                "relay_message",
                "approach_target",
                "dock",
                "patrol",
                "lullaby",
                "dance",
                "check_in",
                "switch_persona",
                "chat",
                "idle",
            ],
        },
        "action_target": {"type": "STRING", "nullable": True},
        "target_coords": {"type": "ARRAY", "items": {"type": "NUMBER"}, "nullable": True},
        "spoken_response": {"type": "STRING"},
        "emotion": {
            "type": "STRING",
            "enum": ["HAPPY", "CURIOUS", "LOVING", "SLEEPY", "ALERT"],
        },
        "memory_note": {"type": "STRING", "nullable": True},
    },
    "required": [
        "scene_description",
        "detected_objects",
        "recommended_action",
        "spoken_response",
        "emotion",
    ],
}


class VLMAgent:
    """
    Multimodal scene reasoning agent connecting visual observations & memory
    to high-level physical AI intentions and dialogue.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        memory: Optional[CompanionMemory] = None,
    ):
        load_local_env()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        preferred = model_name or os.environ.get("KINBOT_MODEL") or DEFAULT_MODEL_CHAIN[0]
        self.model_chain: List[str] = [preferred] + [m for m in DEFAULT_MODEL_CHAIN if m != preferred]
        self.model_name = preferred
        self._disabled_models = set()  # Skip models with limit:0 quota or 404
        self._cooldown_models: Dict[str, float] = {}  # Temporary 503 cooldown timestamps
        self.detector = TargetDetector()
        self.memory = memory or CompanionMemory()
        self.client = None

        if self.api_key:
            try:
                from google import genai
                from google.genai import types
                self.client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(
                        timeout=15000,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
                print(f"[VLMAgent] Initialized Gemini client (preferred='{self.model_name}', free-tier fallback chain active).")
            except Exception as e:
                print(f"[VLMAgent] Failed to initialize google-genai: {e}. Using local perception fallback.")

    def analyze_and_plan(
        self,
        frame_rgb: Optional[np.ndarray],
        user_prompt: str = "",
        pose: Optional[Tuple[float, float, float]] = None,
        sonar_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Analyze current visual scene + companion memory and return a structured plan
        with measured latency_ms and model_used metadata.
        """
        t0 = time.perf_counter()

        if frame_rgb is None or frame_rgb.size == 0:
            return {
                "scene_description": "Camera feed unavailable.",
                "detected_objects": [],
                "recommended_action": "idle",
                "action_target": None,
                "target_coords": None,
                "spoken_response": "I cannot see right now, let me stay put safely.",
                "emotion": "ALERT",
                "latency_ms": 0,
                "model_used": "none",
            }

        now = time.monotonic()
        if self.client:
            for candidate_model in self.model_chain:
                if candidate_model in self._disabled_models:
                    continue
                if self._cooldown_models.get(candidate_model, 0.0) > now:
                    continue
                try:
                    plan = self._query_gemini(
                        candidate_model,
                        frame_rgb,
                        user_prompt=user_prompt,
                        pose=pose,
                        sonar_m=sonar_m,
                    )
                    plan["latency_ms"] = int(round((time.perf_counter() - t0) * 1000))
                    plan["model_used"] = candidate_model
                    self.model_name = candidate_model
                    return plan
                except Exception as e:
                    err_str = str(e)
                    print(f"[VLMAgent] '{candidate_model}' unavailable ({err_str[:120]}).")
                    if "limit: 0" in err_str or "NOT_FOUND" in err_str or "404" in err_str:
                        self._disabled_models.add(candidate_model)
                    elif "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                        self._cooldown_models[candidate_model] = time.monotonic() + 60.0

        plan = self._local_perception_fallback(frame_rgb, user_prompt)
        plan["latency_ms"] = int(round((time.perf_counter() - t0) * 1000))
        plan["model_used"] = "local-opencv-fallback"
        return plan

    def _query_gemini(
        self,
        model_id: str,
        frame_rgb: np.ndarray,
        user_prompt: str,
        pose: Optional[Tuple[float, float, float]],
        sonar_m: Optional[float],
    ) -> Dict[str, Any]:
        """Query Gemini multimodal model with camera frame, memory, and spatial context."""
        from google.genai import types

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        _, jpeg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
        image_bytes = jpeg_buf.tobytes()

        persona_cfg = self.memory.get_persona_config()
        mem_json = self.memory.summary_for_prompt()
        pose_str = f"({pose[0]:.2f}, {pose[1]:.2f}, yaw={pose[2]:.2f} rad)" if pose else "unknown"
        sonar_str = f"{sonar_m * 100:.1f} cm" if sonar_m is not None else "unknown"

        system_instruction = (
            f"{persona_cfg['system_focus']}\n"
            f"Persistent Memory: {mem_json}\n"
            f"Pose: {pose_str} | Forward Sonar: {sonar_str}\n"
            "Home Landmarks (XY meters):\n"
            "  - Living Room Sofa / Amma / Mummy: [1.25, 0.82]\n"
            "  - Center Coffee Table: [-0.30, 0.62]\n"
            "  - Terracotta Flower Pot / Plant: [0.52, -0.82]\n"
            "  - Washroom Doorway: [-1.25, 2.35]\n"
            "  - Nursery Crib: [-1.20, 1.45]\n"
            "  - Charging Dock (ArUco tag): action='dock', action_target='docking_station'\n"
            "  - Visual Objects (approach_target): 'green_bottle', 'red_cube', 'yellow_ball', 'blue_box'\n"
            "Rules:\n"
            "1. Keep spoken_response warm, bubbly, and concise (1-2 sentences) for phone TTS.\n"
            "2. Check on Mom/Amma -> recommended_action='check_in', target_coords=[1.25, 0.82].\n"
            "3. Dock/charge -> recommended_action='dock', action_target='docking_station'.\n"
            "4. Drive to center table / flower pot & inspect -> recommended_action='inspect_landmark', action_target='<name>', target_coords=<XY>.\n"
            "5. Deliver verbatim message ('go to X and tell them <msg>') -> recommended_action='relay_message', action_target='<exact verbatim msg>', target_coords=<person XY>.\n"
            "6. Casual small talk or spatial Q&A ('where is the washroom/Amma?', 'hi PookieBot') -> recommended_action='chat' using memory & landmarks without unnecessary motion.\n"
            "7. Never override the <20cm local Tier-1 safety stop."
        )

        prompt = user_prompt or "Describe what you see and suggest a caring next step."

        thinking_cfg = (
            types.ThinkingConfig(thinking_budget=0)
            if model_id == "gemini-3.5-flash"
            else None
        )

        response = self.client.models.generate_content(
            model=model_id,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.25,
                response_mime_type="application/json",
                response_schema=RESPONSE_SCHEMA,
                thinking_config=thinking_cfg,
            ),
        )

        raw_text = (response.text or "").strip()
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL)
        parsed = json.loads(raw_text)
        parsed.setdefault("action_target", None)
        parsed.setdefault("target_coords", None)
        parsed.setdefault("memory_note", None)
        return parsed

    def _local_perception_fallback(self, frame_rgb: np.ndarray, user_prompt: str) -> Dict[str, Any]:
        """
        Deterministic offline visual reasoning engine using color segmentation,
        ArUco landmark recognition, and word-boundary intent rules.
        """
        detected = []
        best_target = None
        best_area = 0

        for t in [
            TargetType.RED_CUBE,
            TargetType.YELLOW_BALL,
            TargetType.GREEN_BOTTLE,
            TargetType.BLUE_BOX,
            TargetType.DOCKING_STATION,
        ]:
            res = self.detector.detect(frame_rgb, t)
            if res["found"]:
                name = t.value.replace("_", " ")
                err_x = res.get("error_x", 0.0)
                pos_str = "center" if abs(err_x) < 0.25 else ("right" if err_x > 0 else "left")
                detected.append(f"{name} ({pos_str})")
                area = res.get("area", 0)
                if area > best_area:
                    best_area = area
                    best_target = name

        prompt_lower = user_prompt.lower()
        persona = self.memory.get_persona()
        fp = self.memory.data.get("family_profile", {})
        recipient = fp.get("parent_name", "Amma")
        caregiver = fp.get("caregiver_name", "Rahul")

        if re.search(r"\b(dock|charge|charging|go back to dock|return home)\b", prompt_lower):
            return {
                "scene_description": f"Ready to return to charging pad. Visible: {', '.join(detected) or 'open floor'}.",
                "detected_objects": detected,
                "recommended_action": "dock",
                "action_target": "docking_station",
                "target_coords": None,
                "spoken_response": "Heading back to my charging dock now.",
                "emotion": "SLEEPY",
                "memory_note": "Initiated ArUco auto-dock",
            }

        relay_match = re.search(
            r"\b(?:tell|say\s+to|inform)\s+(?!me\b|us\b|you\b)(?:amma|mom|mummy|[a-z]{2,})\s*(?:that|:)?\s+(.+)$",
            user_prompt.strip(),
            flags=re.IGNORECASE,
        )
        if (
            relay_match
            and "check on" not in prompt_lower
            and "flower pot" not in prompt_lower
            and "center table" not in prompt_lower
            and re.search(r"\b(go|deliver|tell|say\s+to|message|inform)\b", prompt_lower)
        ):
            verbatim = relay_match.group(1).strip().strip('"\'')
            person_entry = self.memory.find_person_coords(prompt_lower)
            person_name = person_entry["name"] if person_entry else recipient
            coords = person_entry["coords"] if person_entry else [1.25, 0.82]
            return {
                "scene_description": f"Relaying exact message to {person_name} at {coords}.",
                "detected_objects": detected,
                "recommended_action": "relay_message",
                "action_target": verbatim,
                "target_coords": coords,
                "spoken_response": f"On my way to tell {person_name}: {verbatim}",
                "emotion": "LOVING",
                "memory_note": f"Relayed to {person_name}: {verbatim}",
            }

        if re.search(r"\b(center table|coffee table|table)\b", prompt_lower):
            return {
                "scene_description": "Navigating to the wooden center coffee table.",
                "detected_objects": detected,
                "recommended_action": "inspect_landmark",
                "action_target": "center_table",
                "target_coords": [-0.30, 0.62],
                "spoken_response": "Heading over to the center table to take a closer look!",
                "emotion": "CURIOUS",
                "memory_note": "Visited center table",
            }

        if re.search(r"\b(flower pot|flowerpot|flower|plant|pot|terracotta)\b", prompt_lower):
            return {
                "scene_description": "Driving toward the potted terracotta plant to inspect it.",
                "detected_objects": detected,
                "recommended_action": "inspect_landmark",
                "action_target": "flower_pot",
                "target_coords": [0.52, -0.82],
                "spoken_response": "Let me roll closer to that terracotta flower pot and inspect it for you!",
                "emotion": "CURIOUS",
                "memory_note": "Inspected flower pot",
            }

        if re.search(r"\b(washroom|bathroom|restroom|toilet)\b", prompt_lower):
            if re.search(r"\b(go|take me|lead|guide|drive|navigate)\b", prompt_lower):
                return {
                    "scene_description": "Guiding toward the washroom doorway in the North-West hallway.",
                    "detected_objects": detected,
                    "recommended_action": "navigate_waypoint",
                    "action_target": "washroom",
                    "target_coords": [-1.25, 2.35],
                    "spoken_response": "The washroom is down the North-West hallway—follow me gently!",
                    "emotion": "HAPPY",
                    "memory_note": "Guided toward washroom",
                }
            return {
                "scene_description": "Answering washroom location from semantic room map.",
                "detected_objects": detected,
                "recommended_action": "chat",
                "action_target": "washroom",
                "target_coords": None,
                "spoken_response": "The washroom is in the North-West corner just past the center coffee table and crib!",
                "emotion": "HAPPY",
                "memory_note": None,
            }

        if re.search(r"\bwhere\b", prompt_lower):
            learned = self.memory.find_person_coords(prompt_lower)
            if learned:
                return {
                    "scene_description": f"Checking episodic sightings for {learned['name']}.",
                    "detected_objects": detected,
                    "recommended_action": "chat",
                    "action_target": learned["name"],
                    "target_coords": None,
                    "spoken_response": f"I last saw {learned['name']} ({learned['relation']}) by the {learned['spot']}! Want me to roll over?",
                    "emotion": "CURIOUS",
                    "memory_note": None,
                }

        if re.search(r"\b(mom|amma|mummy|parent|living room|sofa|water|hydrate|drink|medicine|pill|check on)\b", prompt_lower):
            return {
                "scene_description": f"Navigating toward {recipient} in the living room.",
                "detected_objects": detected,
                "recommended_action": "check_in",
                "action_target": "living_room_sofa",
                "target_coords": [1.25, 0.82],
                "spoken_response": (
                    f"On my way! Hi {recipient}—time for a sip of water and a quick hello from {caregiver}."
                ),
                "emotion": "LOVING",
                "memory_note": f"Hydration check-in for {recipient}",
            }

        if re.search(r"\b(sleep|lullaby|bedtime|soothe|nap)\b", prompt_lower):
            return {
                "scene_description": f"Calm room view with {', '.join(detected) or 'quiet space'}.",
                "detected_objects": detected,
                "recommended_action": "lullaby",
                "action_target": None,
                "target_coords": None,
                "spoken_response": "Playing gentle music for restful sleep. Sweet dreams!",
                "emotion": "SLEEPY",
                "memory_note": "Soothing lullaby routine",
            }

        if re.search(r"\b(dance|party|celebrate)\b", prompt_lower):
            return {
                "scene_description": f"Open floor around {', '.join(detected) or 'living area'}.",
                "detected_objects": detected,
                "recommended_action": "dance",
                "action_target": None,
                "target_coords": None,
                "spoken_response": "Let's celebrate together! Watch me spin!",
                "emotion": "HAPPY",
                "memory_note": None,
            }

        resolved = self.detector.resolve_target(prompt_lower)
        if resolved is not None and re.search(r"\b(go|find|fetch|get|approach|reach|drive|navigate)\b", prompt_lower):
            t_name = resolved.value.replace("_", " ")
            return {
                "scene_description": f"Targeting {t_name} via visual servoing.",
                "detected_objects": detected,
                "recommended_action": "approach_target",
                "action_target": resolved.value,
                "target_coords": None,
                "spoken_response": f"Locking onto the {t_name} now!",
                "emotion": "CURIOUS",
                "memory_note": None,
            }

        if re.search(r"\b(hi|hello|hey|how are you|who are you|good morning|good evening)\b", prompt_lower):
            return {
                "scene_description": f"[{persona}] Bubbly companion greeting.",
                "detected_objects": detected,
                "recommended_action": "chat",
                "action_target": None,
                "target_coords": None,
                "spoken_response": f"Hi there! I'm PookieBot, happy to keep you company—I currently see {', '.join(detected) or 'our cozy living room'}!",
                "emotion": "HAPPY",
                "memory_note": None,
            }

        obj_str = ", ".join(detected) if detected else "a calm, clear home space"
        return {
            "scene_description": f"[{persona}] I see {obj_str}.",
            "detected_objects": detected,
            "recommended_action": "chat",
            "action_target": best_target,
            "target_coords": None,
            "spoken_response": f"I see {obj_str}. Everything looks safe!",
            "emotion": "HAPPY",
            "memory_note": None,
        }


# =====================================================================
# Standalone Unit Test
# =====================================================================
if __name__ == "__main__":
    import mujoco
    from core.vision import SimVision

    print("=== Testing KinBot Multimodal VLM Agent ===")
    xml_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "simulation", "models", "kinbot_home.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    vision = SimVision(model, data, camera_name="robot_eye_camera")
    frame = vision.capture_frame()
    vision.close()

    agent = VLMAgent()
    res = agent.analyze_and_plan(
        frame,
        "KinBot, what do you see in the living room, and should we check on Amma?",
        pose=(0.0, 0.0, 0.0),
        sonar_m=1.5,
    )
    print("\nVLM Perception & Reasoning Output:")
    print(json.dumps(res, indent=2))

    assert "detected_objects" in res
    assert "recommended_action" in res
    assert "spoken_response" in res
    assert "model_used" in res
    print("\n✅ VLM Agent Verification Passed Successfully!")
