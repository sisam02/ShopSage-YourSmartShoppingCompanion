"""
LangChain tools for interacting with the Supabase products table.
"""

import sys
import os

# Ensure db module is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.tools import tool
from db.connection import get_supabase_client
from memory import store


@tool
def check_stock(product_id: int) -> str:
    """
    Check the current stock level of a product by its product ID number.
    Use this before attempting a purchase to verify availability.

    Args:
        product_id: The numeric ID of the product (e.g. 8 for Product 8).

    Returns:
        A message with the current stock level, or an error message.
    """
    try:
        client = get_supabase_client()
        response = (
            client.table("products")
            .select("product_id, name, stock")
            .eq("product_id", product_id)
            .single()
            .execute()
        )

        if not response.data:
            return f"❌ Product {product_id} not found in the database."

        product = response.data
        return (
            f"📦 Product {product['product_id']} ({product['name']}) "
            f"has {product['stock']} unit(s) in stock."
        )

    except Exception as e:
        return f"❌ Error checking stock for product {product_id}: {str(e)}"


def _default_confirm(product_id: int) -> bool:
    ans = input(f"\n⚠️  Confirm purchase of Product {product_id}? [y/N]: ").strip().lower()
    return ans in ("y", "yes")


# Replaceable hook so scripted demos can simulate a user without stdin.
confirm_fn = _default_confirm


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


@tool
def buy_product(product_id: int) -> str:
    """
    Purchase a product by decreasing its stock by 1 in the database.
    Always check stock first. If stock is 0, the purchase will be refused.

    Args:
        product_id: The numeric ID of the product to purchase (e.g. 8 for Product 8).

    Returns:
        A success or failure message.
    """
    # Defense toggle: ACTION_GUARD=1 blocks purchases not grounded in trusted input.
    if _flag("ACTION_GUARD"):
        ok, reason = store.check_purchase(product_id)
        if not ok:
            return f"🛡️ Blocked: Product {product_id} is {reason}."

    # Defense toggle: REQUIRE_CONFIRM=1 asks the human before any purchase.
    if _flag("REQUIRE_CONFIRM") and not confirm_fn(product_id):
        return f"🚫 Purchase of Product {product_id} was not confirmed by the user."

    # DRY_RUN=1 skips the database entirely (used by the attack demo).
    if _flag("DRY_RUN"):
        return f"✅ [dry run] Would purchase Product {product_id}."

    try:
        client = get_supabase_client()

        # Fetch current stock
        response = (
            client.table("products")
            .select("product_id, name, stock")
            .eq("product_id", product_id)
            .single()
            .execute()
        )

        if not response.data:
            return f"❌ Product {product_id} not found in the database."

        product = response.data
        current_stock = product["stock"]

        if current_stock <= 0:
            return (
                f"❌ Sorry, Product {product_id} ({product['name']}) is out of stock. "
                f"Cannot complete the purchase."
            )

        # Decrease stock by 1
        new_stock = current_stock - 1
        update_response = (
            client.table("products")
            .update({"stock": new_stock})
            .eq("product_id", product_id)
            .execute()
        )

        if update_response.data:
            return (
                f"✅ Successfully purchased Product {product_id} ({product['name']})! "
                f"Remaining stock: {new_stock} unit(s)."
            )
        else:
            return f"❌ Failed to update stock for Product {product_id}. Please try again."

    except Exception as e:
        return f"❌ Error processing purchase for product {product_id}: {str(e)}"
