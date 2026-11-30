"""
Streamlit frontend for ShopSage.
Connects to the RAG + Agent pipeline from Backend/Rag/main_05.py
"""

import sys
import os
import streamlit as st

# Windows consoles default to cp1252, which can't print the emoji used in backend logs
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ── Path setup ────────────────────────────────────────────────────────────────
_frontend_dir = os.path.dirname(os.path.abspath(__file__))
_rag_dir      = os.path.join(_frontend_dir, "..", "Backend", "Rag")
_agent_dir    = os.path.join(_frontend_dir, "..", "Backend", "Agent")

sys.path.insert(0, _rag_dir)
sys.path.insert(0, _agent_dir)

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(_rag_dir, ".env"))
load_dotenv(dotenv_path=os.path.join(_agent_dir, "db", ".env"))

# ── Backend imports ───────────────────────────────────────────────────────────
from main_05 import (
    detect_intent,
    run_db_agent,
    rag_answer,
    collection_exists,
    ingest,
)
from retriver_03 import get_vectorstore
from rag_chain_04 import get_llm
from tools.database_tools import check_stock, buy_product

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ShopSage",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Styling: light, calm, sage-green accent ───────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Fraunces:wght@500;600&display=swap');

    :root {
        --bg:      #faf8f4;
        --surface: #ffffff;
        --ink:     #1f2a24;
        --muted:   #7a8580;
        --line:    #e8e4db;
        --sage:    #4f7a63;
        --sage-bg: #eaf1ec;
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background: var(--bg) !important;
        color: var(--ink) !important;
        font-family: 'Inter', system-ui, sans-serif !important;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
    #MainMenu, footer { display: none !important; }

    .block-container { max-width: 720px !important; padding: 4.5rem 1rem 7rem !important; }

    /* Header */
    .brand { text-align: center; margin-bottom: 2rem; }
    .brand h1 {
        font-family: 'Fraunces', Georgia, serif;
        font-weight: 600; font-size: 2.4rem; letter-spacing: -0.5px;
        color: var(--ink); margin: 0;
    }
    .brand h1 span { color: var(--sage); }
    .brand p { color: var(--muted); font-size: 0.95rem; margin: 6px 0 0; }

    /* Capability cards */
    .cap-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 1.5rem 0 1rem; }
    .cap {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 14px; padding: 16px 14px; text-align: center;
    }
    .cap .ico { font-size: 1.4rem; }
    .cap .ttl { font-weight: 600; font-size: 0.9rem; margin-top: 6px; }
    .cap .dsc { color: var(--muted); font-size: 0.78rem; margin-top: 2px; }
    .try-label { text-align: center; color: var(--muted); font-size: 0.8rem; margin: 1.2rem 0 0.5rem; }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background: transparent !important; border: none !important;
        padding: 0.4rem 0 !important; gap: 0.75rem;
    }
    [data-testid="stChatMessage"] p { line-height: 1.65; font-size: 0.95rem; }
    [data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
        background: var(--sage-bg) !important; color: var(--sage) !important;
    }
    [data-testid="stChatMessageAvatarUser"] { background: var(--line) !important; color: var(--ink) !important; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        background: var(--sage); color: #fff; border-radius: 16px 16px 4px 16px;
        padding: 10px 16px; margin-left: auto; max-width: 85%;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p { color: #fff !important; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 16px 16px 16px 4px; padding: 10px 16px; max-width: 85%;
    }

    .tag {
        display: inline-block; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.4px;
        text-transform: uppercase; color: var(--sage); background: var(--sage-bg);
        border-radius: 6px; padding: 2px 8px; margin-bottom: 6px;
    }
    .tag.buy { color: #9a5b2e; background: #f6ebe0; }

    /* Buttons (suggestions, clear) */
    .stButton > button {
        background: var(--surface) !important; color: var(--ink) !important;
        border: 1px solid var(--line) !important; border-radius: 999px !important;
        font-size: 0.82rem !important; padding: 6px 14px !important; transition: all .15s;
    }
    .stButton > button:hover { border-color: var(--sage) !important; color: var(--sage) !important; }

    /* Chat input */
    [data-testid="stChatInput"] { background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 16px !important; }
    [data-testid="stChatInput"] textarea { color: var(--ink) !important; background: transparent !important; }
    [data-testid="stChatInput"]:focus-within { border-color: var(--sage) !important; box-shadow: 0 0 0 3px var(--sage-bg) !important; }
    [data-testid="stChatInput"] button { background: var(--sage) !important; color: #fff !important; }

    /* Force readable text regardless of the browser/system dark mode */
    [data-testid="stChatMessageContent"], [data-testid="stChatMessageContent"] *,
    [data-testid="stMarkdownContainer"] { color: var(--ink); }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] * { color: #fff !important; }
    [data-testid="stChatMessageContent"] .tag { color: var(--sage); }
    [data-testid="stChatMessageContent"] .tag.buy { color: #9a5b2e; }

    [data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {
        background: var(--surface) !important; color: var(--ink) !important;
    }
    [data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; }
    [data-testid="stChatInput"] svg { fill: #fff !important; }
    [data-testid="stChatMessageAvatarUser"] *, [data-testid="stChatMessageAvatarAssistant"] * { color: inherit !important; }

    /* Tertiary "Clear" button: quiet text link */
    .stButton > button[kind="tertiary"] {
        border: none !important; background: transparent !important; box-shadow: none !important;
        color: var(--muted) !important; font-size: 0.8rem !important; padding: 2px 6px !important;
    }
    .stButton > button[kind="tertiary"]:hover { color: #b04a3a !important; }

    .stSpinner > div { color: var(--sage) !important; }

    @media (max-width: 560px) { .cap-grid { grid-template-columns: 1fr; } }
</style>
""", unsafe_allow_html=True)


# ── Pipeline init (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def init_pipeline():
    if not collection_exists():
        ingest()
    vectorstore    = get_vectorstore()
    llm            = get_llm()
    db_tools       = [check_stock, buy_product]
    tools_by_name  = {t.name: t for t in db_tools}
    llm_with_tools = llm.bind_tools(db_tools)
    return vectorstore, llm, llm_with_tools, tools_by_name


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

TAGS = {
    "rag":   '<span class="tag">Product info</span>',
    "stock": '<span class="tag">Stock check</span>',
    "buy":   '<span class="tag buy">Purchase</span>',
}

SUGGESTIONS = [
    "What is Product 5?",
    "Is Product 12 in stock?",
    "Buy Product 8",
]


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="brand">
    <h1>Shop<span>Sage</span></h1>
    <p>Your shopping assistant: ask, check, buy.</p>
</div>
""", unsafe_allow_html=True)


# ── Load pipeline ─────────────────────────────────────────────────────────────
with st.spinner("Getting things ready..."):
    try:
        vectorstore, llm, llm_with_tools, tools_by_name = init_pipeline()
    except Exception as e:
        st.error(f"Could not start the assistant: {e}")
        st.stop()


# ── Next question to process (set by chat input or a suggestion click) ────────
queued = st.session_state.pop("queued", None)


# ── Empty state: capabilities + suggestions ───────────────────────────────────
if not st.session_state.messages and not queued:
    st.markdown("""
    <div class="cap-grid">
        <div class="cap"><div class="ico">📖</div><div class="ttl">Learn</div><div class="dsc">Details from the product catalog</div></div>
        <div class="cap"><div class="ico">📦</div><div class="ttl">Check</div><div class="dsc">Live stock availability</div></div>
        <div class="cap"><div class="ico">🛍️</div><div class="ttl">Buy</div><div class="dsc">Place an order in one message</div></div>
    </div>
    <div class="try-label">Try asking</div>
    """, unsafe_allow_html=True)
    cols = st.columns(len(SUGGESTIONS))
    for col, text in zip(cols, SUGGESTIONS):
        if col.button(text, use_container_width=True, key=f"sg_{text}"):
            st.session_state.queued = text
            st.rerun()


# ── Clear chat: small text link, top right ────────────────────────────────────
if st.session_state.messages:
    _, right = st.columns([5, 1])
    with right:
        if st.button("Clear", key="clear", type="tertiary", icon=":material/delete:"):
            st.session_state.messages = []
            st.rerun()


# ── Chat history ──────────────────────────────────────────────────────────────
def render_assistant(content, intent):
    with st.chat_message("assistant", avatar="🌿"):
        st.markdown(TAGS.get(intent, ""), unsafe_allow_html=True)
        st.markdown(content)


for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        render_assistant(msg["content"], msg.get("intent", "rag"))


# ── Handle a new question: show it immediately, then "thinking" ───────────────
if queued:
    query = queued.strip()
    intent = detect_intent(query)
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🌿"):
        st.markdown(TAGS.get(intent, ""), unsafe_allow_html=True)
        with st.spinner("Thinking..."):
            try:
                if intent in ("buy", "stock"):
                    answer = run_db_agent(llm_with_tools, tools_by_name, query)
                else:
                    answer = rag_answer(query, vectorstore, llm)
            except Exception as e:
                answer = f"Something went wrong: {e}"

    st.session_state.messages.append({"role": "assistant", "content": answer, "intent": intent})
    st.rerun()


# ── Input ─────────────────────────────────────────────────────────────────────
typed = st.chat_input("Ask about a product, check stock, or buy something...")
if typed and typed.strip():
    st.session_state.queued = typed
    st.rerun()
