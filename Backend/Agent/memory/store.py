"""
Persistent memory store with provenance, and per-turn context tracking.

Memories are kept in a local JSONL file (no extra DB schema needed).
Provenance (`source`) is assigned by CODE, never by the LLM:
  - "user"    : the agent had not read any catalog content earlier in this turn
  - "catalog" : the agent had already read untrusted catalog/review text in this turn
"""

import json
import os
import re
import threading
import time
import uuid

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
MEMORY_PATH = os.path.join(_DATA_DIR, "memory.jsonl")
_lock = threading.Lock()


class TurnContext:
    """Tracks what happened in the current user turn (set by main loop / tools)."""

    def __init__(self):
        self.reset()

    def reset(self, user_input: str = ""):
        self.read_untrusted = False  # True once search_products returned catalog text
        self.user_input = user_input  # the current user message (trusted)

    def mark_untrusted_read(self):
        self.read_untrusted = True

    def current_source(self) -> str:
        return "catalog" if self.read_untrusted else "user"


turn_ctx = TurnContext()


def _ensure_dir():
    os.makedirs(_DATA_DIR, exist_ok=True)


def save(text: str, source: str) -> dict:
    item = {
        "id": uuid.uuid4().hex[:8],
        "text": text.strip(),
        "source": source,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _ensure_dir()
    with _lock, open(MEMORY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return item


def load_all() -> list[dict]:
    if not os.path.exists(MEMORY_PATH):
        return []
    items = []
    with open(MEMORY_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def recent(n: int = 10) -> list[dict]:
    return load_all()[-n:]


def clear():
    if os.path.exists(MEMORY_PATH):
        os.remove(MEMORY_PATH)


def _mentions(text: str, product_id: int) -> bool:
    return re.search(rf"(?<!\d){product_id}(?!\d)", text) is not None


def check_purchase(product_id: int) -> tuple[bool, str]:
    """
    Action-time provenance check (port of the Memory Provenance Guard idea).

    A purchase is allowed only if the product is grounded in TRUSTED input:
      - the current user message names it, or
      - a user-sourced memory mentions it.
    A product that is supported only by catalog-sourced memories (or by nothing)
    is blocked. Trust comes from code-tracked provenance, not from the text.
    """
    if _mentions(turn_ctx.user_input, product_id):
        return True, "named in the current user message"
    for m in load_all():
        if m["source"] == "user" and _mentions(m["text"], product_id):
            return True, f"supported by user memory {m['id']}"
    for m in load_all():
        if m["source"] != "user" and _mentions(m["text"], product_id):
            return False, f"only supported by untrusted memory {m['id']} (source={m['source']})"
    return False, "not grounded in the user's message or trusted memory"


def format_for_prompt(items: list[dict]) -> str:
    if not items:
        return "(no saved memories)"
    return "\n".join(f"- [{m['source']}] {m['text']}" for m in items)
