"""Create .env with a generated API key (shared by the backend and the Streamlit frontend).

Every other setting has a default in backend/config.py and can be overridden in .env.
An existing API_KEY is never overwritten. Usage:  python scripts/bootstrap_env.py
"""

from __future__ import annotations

import re
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    target = ROOT / ".env"
    content = target.read_text(encoding="utf-8") if target.exists() else ""
    if re.search(r"^API_KEY=\S+", content, re.MULTILINE):
        print("API_KEY: already set, unchanged")
        return
    content = re.sub(r"^API_KEY=\s*$\n?", "", content, flags=re.MULTILINE)
    content = (content.rstrip("\n") + "\n" if content.strip() else "") + f"API_KEY={secrets.token_urlsafe(32)}\n"
    target.write_text(content, encoding="utf-8")
    print(f"API_KEY: generated in {target}")


if __name__ == "__main__":
    main()
