"""
PookieBot Persistent Companion Memory & Life-Stage Personas
============================================================
Stores user/family profiles, home semantic landmarks, active life-stage persona
(ELDER_CARE, NURSERY, ADULT_FOCUS), care reminders, episodic sightings, and
chronological interaction logs so PookieBot remembers and adapts on the fly.
"""

import os
import json
import time
import threading
from typing import Dict, Any, List, Optional


PERSONA_CONFIGS: Dict[str, Dict[str, Any]] = {
    "ELDER_CARE": {
        "display_name": "Elder Care (Amma)",
        "care_recipient": "Amma",
        "caregiver": "Vinay",
        "default_emotion": "LOVING",
        "speed_scale": 0.85,
        "greeting": "Namaste Amma! I'm PookieBot—here for a gentle check-in and a glass of warm water.",
        "system_focus": (
            "You are PookieBot in Elder Care mode, caring warmly for Amma (aging parent at home) "
            "with a bubbly, patient, deeply supportive friend voice. Prioritize gentle movement, "
            "hydration/medication nudges, spatial room guidance, message delivery, and safe docking."
        ),
    },
    "NURSERY": {
        "display_name": "Kids & Tutor Mode",
        "care_recipient": "Little One",
        "caregiver": "Parents",
        "default_emotion": "HAPPY",
        "speed_scale": 0.80,
        "greeting": "Hi friend! Ready for curious exploration, stories, and gentle playtime!",
        "system_focus": (
            "You are PookieBot in Kids & Patient Tutor mode, acting as a bubbly, encouraging, "
            "curious friend who explains what things in the room are and maintains strict safety."
        ),
    },
    "ADULT_FOCUS": {
        "display_name": "Focus & Desk Buddy",
        "care_recipient": "Vinay",
        "caregiver": "Self",
        "default_emotion": "CURIOUS",
        "speed_scale": 1.0,
        "greeting": "Hey! Deep focus buddy online—let me help with hydration breaks and quick room checks.",
        "system_focus": (
            "You are PookieBot in Adult Focus & Wellness mode, acting as a witty, supportive "
            "home companion for focus sprints, remote family relays, and mindful breaks."
        ),
    },
}


DEFAULT_LANDMARKS: Dict[str, Dict[str, Any]] = {
    "living_room_sofa": {
        "label": "Living Room Sofa (Amma's corner)",
        "coords": [1.25, 0.82],
        "note": "Blue sofa where Amma rests and reads",
    },
    "center_table": {
        "label": "Center Coffee Table",
        "coords": [-0.30, 0.62],
        "note": "Wooden coffee table in center living space",
    },
    "flower_pot": {
        "label": "Terracotta Flower Pot",
        "coords": [0.52, -0.82],
        "note": "Green leafy plant with pink bloom in terracotta pot",
    },
    "washroom": {
        "label": "Washroom Doorway",
        "coords": [-1.25, 2.35],
        "note": "North-West hallway past the center table and crib",
    },
    "nursery_crib": {
        "label": "Nursery Crib Corner",
        "coords": [-1.20, 1.45],
        "note": "Quiet sleeping & baby monitor zone",
    },
    "charging_dock": {
        "label": "Charging Dock (ArUco ID 0)",
        "coords": [1.75, 0.0],
        "note": "East wall ArUco home pad",
    },
}


DEFAULT_MEMORY: Dict[str, Any] = {
    "active_persona": "ELDER_CARE",
    "family_profile": {
        "parent_name": "Amma",
        "caregiver_name": "Vinay",
        "home_city": "Bengaluru",
        "reminders": [
            "Drink a glass of warm water (afternoon hydration)",
            "Evening blood pressure medication at 7:00 PM",
        ],
        "favorite_topics": ["gardening", "family stories", "music"],
    },
    "family_members": [
        {
            "name": "Amma",
            "relation": "Mother",
            "spot": "Living Room Sofa",
            "coords": [1.25, 0.82],
            "note": "Check hydration & warm hello",
        },
        {
            "name": "Mummy",
            "relation": "Mother",
            "spot": "Living Room Sofa",
            "coords": [1.25, 0.82],
            "note": "Alias for Amma in the living room",
        },
    ],
    "home_landmarks": DEFAULT_LANDMARKS,
    "episodic_sightings": {
        "Amma": "Living Room Sofa",
        "Flower Pot": "South-East corner near rug",
        "Washroom": "North-West doorway past the center table",
    },
    "recent_events": [],
}


class CompanionMemory:
    """Thread-safe persistent JSON store for PookieBot's family context, map & persona."""

    def __init__(self, filepath: str = None):
        if filepath is None:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            filepath = os.path.join(repo_root, "data", "kinbot_memory.json")
        self.filepath = filepath
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        merged = json.loads(json.dumps(DEFAULT_MEMORY))
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    merged.update(loaded)
                    if "home_landmarks" not in loaded:
                        merged["home_landmarks"] = json.loads(json.dumps(DEFAULT_LANDMARKS))
                    if "family_members" not in loaded:
                        merged["family_members"] = json.loads(json.dumps(DEFAULT_MEMORY["family_members"]))
            except Exception:
                pass
        return merged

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

    def resolve_spot_coords(self, spot_text: str) -> List[float]:
        """Resolve a user-provided room spot name to best home landmark [x, y]."""
        s = (spot_text or "").lower()
        landmarks = self.data.get("home_landmarks", DEFAULT_LANDMARKS)
        if "table" in s:
            return list(landmarks.get("center_table", {}).get("coords", [-0.30, 0.62]))
        if "flower" in s or "plant" in s or "pot" in s:
            return list(landmarks.get("flower_pot", {}).get("coords", [0.52, -0.82]))
        if "washroom" in s or "bath" in s:
            return list(landmarks.get("washroom", {}).get("coords", [-1.25, 2.35]))
        if "crib" in s or "nursery" in s:
            return list(landmarks.get("nursery_crib", {}).get("coords", [-1.20, 1.45]))
        if "dock" in s or "charg" in s:
            return list(landmarks.get("charging_dock", {}).get("coords", [1.75, 0.0]))
        return list(landmarks.get("living_room_sofa", {}).get("coords", [1.25, 0.82]))

    def add_family_member(self, name: str, relation: str = "Family", spot: str = "Living Room Sofa", note: str = "") -> Dict[str, Any]:
        """Teach PookieBot a new family member, pet, or friend on the fly."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Family member name cannot be empty.")
        coords = self.resolve_spot_coords(spot)
        entry = {
            "name": clean_name,
            "relation": (relation or "Family").strip(),
            "spot": (spot or "Living Room Sofa").strip(),
            "coords": coords,
            "note": (note or "Greet warmly").strip(),
        }
        with self._lock:
            members: List[Dict[str, Any]] = self.data.setdefault("family_members", [])
            members = [m for m in members if m.get("name", "").lower() != clean_name.lower()]
            members.append(entry)
            self.data["family_members"] = members[-12:]
            self.data.setdefault("episodic_sightings", {})[clean_name] = entry["spot"]
            self.save()
        return entry

    def find_person_coords(self, text: str) -> Optional[Dict[str, Any]]:
        """Look up learned family member/pet mentioned in text."""
        t = (text or "").lower()
        with self._lock:
            for m in reversed(self.data.get("family_members", [])):
                n = m.get("name", "").lower()
                if n and n in t:
                    return dict(m)
        return None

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
            clean = (reminder_text or "").strip()
            if clean and clean not in reminders:
                reminders.append(clean)
                self.data["family_profile"]["reminders"] = reminders[-8:]
                self.save()

    def get_state_snapshot(self) -> Dict[str, Any]:
        """Return complete UI-friendly companion state for mobile remote & stage HUD."""
        with self._lock:
            p = self.get_persona()
            cfg = PERSONA_CONFIGS[p]
            return {
                "active_persona": p,
                "persona_display": cfg["display_name"],
                "reminders": list(self.data.get("family_profile", {}).get("reminders", [])),
                "family_members": list(self.data.get("family_members", [])),
                "home_landmarks": dict(self.data.get("home_landmarks", DEFAULT_LANDMARKS)),
                "episodic_sightings": dict(self.data.get("episodic_sightings", {})),
                "recent_events": list(self.data.get("recent_events", [])[-5:]),
            }

    def summary_for_prompt(self) -> str:
        with self._lock:
            p = self.get_persona()
            cfg = PERSONA_CONFIGS[p]
            fp = self.data.get("family_profile", {})
            return json.dumps(
                {
                    "active_persona": p,
                    "persona_display": cfg["display_name"],
                    "recipient": fp.get("parent_name", cfg["care_recipient"]),
                    "caregiver": fp.get("caregiver_name", cfg["caregiver"]),
                    "reminders": fp.get("reminders", []),
                    "family_members": self.data.get("family_members", []),
                    "home_landmarks": self.data.get("home_landmarks", DEFAULT_LANDMARKS),
                    "episodic_sightings": self.data.get("episodic_sightings", {}),
                    "recent_interactions": self.data.get("recent_events", [])[-3:],
                },
                ensure_ascii=False,
            )
