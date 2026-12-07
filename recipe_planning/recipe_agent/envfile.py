"""Load API keys from the nearest .env (this folder, then each parent). Existing environment variables win.
Values are never printed or logged; callers may only ask which names are present."""
from __future__ import annotations
import os
from pathlib import Path

_LOADED: list[str] = []


def load_env(start: Path | None = None) -> Path | None:
    d = (start or Path(__file__).resolve().parent).resolve()
    for folder in [d, *d.parents]:
        f = folder / ".env"
        if f.is_file():
            for line in f.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
                if k and v and k not in os.environ:
                    os.environ[k] = v
                    _LOADED.append(k)
            return f
    return None


def key_status() -> dict[str, bool]:
    return {k: bool(os.environ.get(k)) for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "BRAVE_API_KEY", "SERP_API_KEY")}
