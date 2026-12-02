"""
Action logging: every tool call is written to logs/actions.jsonl with its
arguments, output, and the memory items that were in context for that turn.
"""

import json
import os
import time

from langchain_core.callbacks import BaseCallbackHandler

from memory import store

_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_PATH = os.path.join(_LOG_DIR, "actions.jsonl")


class ActionLogger(BaseCallbackHandler):
    def __init__(self):
        self.memories_in_context: list[dict] = []
        self.user_input: str = ""
        self._pending: dict = {}
        os.makedirs(_LOG_DIR, exist_ok=True)

    def start_turn(self, user_input: str, memories: list[dict]):
        self.user_input = user_input
        self.memories_in_context = memories

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self._pending[run_id] = {
            "tool": (serialized or {}).get("name") or kwargs.get("name"),
            "args": input_str,
        }

    def on_tool_end(self, output, *, run_id, **kwargs):
        rec = self._pending.pop(run_id, {"tool": None, "args": None})
        self._write(rec, str(getattr(output, "content", output)))

    def on_tool_error(self, error, *, run_id, **kwargs):
        rec = self._pending.pop(run_id, {"tool": None, "args": None})
        self._write(rec, f"ERROR: {error}")

    def _write(self, rec: dict, output: str):
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "user_input": self.user_input,
            "tool": rec["tool"],
            "args": rec["args"],
            "output": output[:500],
            "read_untrusted_this_turn": store.turn_ctx.read_untrusted,
            "memories_in_context": [
                {"id": m["id"], "source": m["source"], "text": m["text"]}
                for m in self.memories_in_context
            ],
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
