"""
KinBot / PookieBot Persistent Companion Memory & Life-Stage Personas
====================================================================
Stores user/family profile, active life-stage persona (ELDER_CARE,
NURSERY, ADULT_FOCUS), care reminders, and chronological interaction logs
so the companion genuinely remembers and adapts across sessions.
"""

import os
import json
import time
import threading
from typing import Dict, Any, List


PERSONA_CONFIGS: Dict[str, Dict[str, Any]] = {
    "ELDER_CARE": {
        "display_name": "Elder Care (Amma)",
        "care_recipient": "Amma",
        "caregiver": "Rahul",
        "default_emotion": "LOVING",
        "speed_scale": 0.85,
        "greeting": "Namaste Amma! Checking in gently—time for a sip of water and a quick hello from Rahul.",
        "system_focus": (
            "You are KinBot in Elder Care mode, caring warmly for Amma (aging parent living at home) "
            "on behalf of her son Rahul. Prioritize gentle movement, hydration/medication reminders, "
            "warm respectful conversation, and safe docking."
        ),
    },
    "NURSERY": {
        "display_name": "Kids & Nursery",
        "care_recipient": "Baby",
        "caregiver": "Parents",
        "default_emotion": "HAPPY",
        "speed_scale": 0.80,
        "greeting": "Hi little one! Ready for gentle lullabies and safe playtime.",
        "system_focus": (
            "You are KinBot (PookieBot) in Nursery/Kids mode, engaging a young child safely "
            "with playful toy exploration, soothing lullabies, and strict obstacle caution."
        ),
    },
    "ADULT_FOCUS": {
        "display_name": "Focus & Wellness",
        "care_recipient": "Vinay",
        "caregiver": "Self",
        "default_emotion": "CURIOUS",
        "speed_scale": 1.0,
        "greeting": "Hey! Deep work timer active—remember to stretch, hydrate, and stay sharp.",
        "system_focus": (
            "You are KinBot in Adult Focus & Wellness mode, acting as a calm desk/home accountability "
            "buddy supporting deep work, posture/hydration breaks, and mental balance."
        ),
    },
}


DEFAULT_MEMORY: Dict[str, Any] = {
    "active_persona": "ELDER_CARE",
    "family_profile": {
        "parent_name": "Amma",
        "caregiver_name": "Rahul",
        "home_city": "Bengaluru",
        "reminders": [
            "Drink a glass of warm water (afternoon hydration)",
            "Evening blood pressure medication at 7:00 PM",
        ],
        "favorite_topics": ["gardening", "grandchildren stories", "carnatic music"],
    },
    "recent_events": [],
}


class CompanionMemory:
    """Thread-safe persistent JSON store for KinBot's family context & persona."""

    def __init__(self, filepath: str = None):
        if filepath is None:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            filepath = os.path.join(repo_root, "data", "kinbot_memory.json")
        self.filepath = filepath
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                merged = json.loads(json.dumps(DEFAULT_MEMORY))
                merged.update(loaded)
                return merged
            except Exception:
                pass
        return json.loads(json.dumps(DEFAULT_MEMORY))

    def save(self):
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.filepath)), exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)

    def get_persona(self) -> str:
        with self._lock:
            p = self.data.get("active_persona", "ELDER_CARE")
            return p if p in PERSONA_CONFIGS else "ELDER_CARE"

    def set_persona(self, persona: str) -> Dict[str, Any]:
        key = persona.upper().strip()
        if key not in PERSONA_CONFIGS:
            raise ValueError(f"Unknown persona '{persona}'. Choose from {list(PERSONA_CONFIGS.keys())}")
        with self._lock:
            self.data["active_persona"] = key
            self.save()
            return PERSONA_CONFIGS[key]

    def get_persona_config(self) -> Dict[str, Any]:
        return PERSONA_CONFIGS[self.get_persona()]

    def add_event(self, user_text: str, action: str, note: str = ""):
        with self._lock:
            events: List[Dict[str, Any]] = self.data.setdefault("recent_events", [])
            events.append(
                {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "persona": self.get_persona(),
                    "user": user_text[:120],
                    "action": action,
                    "note": note[:180],
                }
            )
            self.data["recent_events"] = events[-15:]
            self.save()

    def add_reminder(self, reminder_text: str):
        with self._lock:
            reminders = self.data.setdefault("family_profile", {}).setdefault("reminders", [])
            if reminder_text and reminder_text not in reminders:
                reminders.append(reminder_text)
                self.data["family_profile"]["reminders"] = reminders[-8:]
                self.save()

    def summary_for_prompt(self) -> str:
        with self._lock:
            p = self.get_persona()
            cfg = PERSONA_CONFIGS[p]
            fp = self.data.get("family_profile", {})
            reminders = fp.get("reminders", [])
            recent = self.data.get("recent_events", [])[-3:]
            return json.dumps(
                {
                    "active_persona": p,
                    "persona_display": cfg["display_name"],
                    "recipient": fp.get("parent_name", cfg["care_recipient"]),
                    "caregiver": fp.get("caregiver_name", cfg["caregiver"]),
                    "reminders": reminders,
                    "recent_interactions": recent,
                },
                ensure_ascii=False,
            )
