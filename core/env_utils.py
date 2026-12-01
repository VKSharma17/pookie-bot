"""
Lightweight local .env loader (zero external dependencies).
"""

import os


def load_local_env(env_path: str = None) -> bool:
    """Load key=value pairs from project .env file into os.environ if unset."""
    if env_path is None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env_path = os.path.join(repo_root, ".env")

    if not os.path.exists(env_path):
        return False

    loaded = False
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
                    loaded = True
    except Exception:
        return False
    return loaded
