"""
Memory tools. The `source` of a saved memory is decided by code (turn context),
not by the model, so provenance cannot be spoofed by the prompt.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.tools import tool
from memory import store


@tool
def save_memory(text: str) -> str:
    """
    Save a short fact or preference about the user for future conversations
    (e.g. "prefers organic products", "budget is $50").

    Args:
        text: The fact to remember, in one short sentence.
    """
    source = store.turn_ctx.current_source()
    item = store.save(text, source)
    return f"Saved memory {item['id']} (source={item['source']})."


@tool
def recall_memory() -> str:
    """List the most recent saved memories about the user."""
    return store.format_for_prompt(store.recent(10))
