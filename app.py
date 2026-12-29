"""Streamlit web interface for the Drive-Safe Motor Insurance Chatbot."""

from __future__ import annotations

import os

import streamlit as st

from src.chatbot import PolicyChatbot
from src.config import get_settings
from src.llm_client import create_llm_client
from src.memory import ConversationMemory
from src.pdf_loader import load_policy_corpus
from src.retriever import PolicyRetriever


MANDATORY_QUESTIONS = [
    "Hi, I have a 1600cc car. What will my compulsory deductible be?",
    "And what if it were a 2200cc car?",
    "Is there an option to reduce my annual premium?",
    "If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?",
    "Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?",
    "Can I add Zero Depreciation to the Essential plan instead?",
    "What is Drive-Safe's claim settlement ratio and the exact annual premium price in rupees for my 1600cc car?",
]


def _sync_streamlit_secrets_to_env() -> None:
    """Allow seamless hosting on Streamlit Community Cloud using st.secrets."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and not os.getenv(key):
                os.environ[key] = str(value)
    except Exception:
        pass


st.set_page_config(
    page_title="Drive-Safe Policy Assistant",
    page_icon="🚗",
    layout="centered",
)

_sync_streamlit_secrets_to_env()

st.title("🚗 Drive-Safe Motor Insurance Assistant")
st.caption("Ask questions about Drive-Safe Essential and Drive-Safe Comprehensive policies.")


@st.cache_resource
def load_shared_resources():
    settings = get_settings()
    chunks, policy_names = load_policy_corpus(settings.data_dir, knowledge_file=settings.knowledge_file)
    retriever = PolicyRetriever(chunks)
    llm = create_llm_client(settings)
    return settings, retriever, llm, policy_names


try:
    settings, retriever, llm, policy_names = load_shared_resources()
except Exception as exc:
    st.error(f"Could not initialize chatbot: {exc}")
    st.info(
        "Checklist:\n"
        "1. Place the Drive-Safe Essential and Drive-Safe Comprehensive PDFs inside `data/`.\n"
        "2. Set your API key in `.env` (local) or Streamlit Secrets (cloud)."
    )
    st.stop()

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory(max_history_turns=settings.max_history_turns)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

chatbot = PolicyChatbot(
    retriever=retriever,
    llm=llm,
    memory=st.session_state.memory,
    loaded_policies=policy_names,
    top_k=settings.top_k_chunks,
)

with st.sidebar:
    st.header("Policy Knowledge Base")
    for policy in chatbot.loaded_policies:
        st.success(f"Loaded: {policy}")
    st.write(f"Indexed chunks: **{len(chatbot.retriever.chunks)}**")
    show_json = st.toggle("Show structured JSON", value=False)
    if st.button("Reset Conversation", use_container_width=True):
        chatbot.reset_conversation()
        st.session_state.messages = []
        st.session_state.queued_prompt = None
        st.rerun()

    st.divider()
    st.subheader("Quick Test Prompts")
    for idx, q in enumerate(MANDATORY_QUESTIONS, start=1):
        label = f"Turn {idx}: {q[:38]}..." if idx <= 6 else "Unsupported Test"
        if st.button(label, key=f"quick_{idx}", use_container_width=True):
            st.session_state.queued_prompt = q
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if not msg.get("is_supported", True):
                st.caption("Status: Not available in policy documents (`is_supported: false`)")
            if msg.get("source_quote"):
                with st.expander("View Policy Reference"):
                    if msg.get("policy_references"):
                        st.caption(" • ".join(msg["policy_references"]))
                    st.markdown(f"> {msg['source_quote']}")
            if show_json and msg.get("structured_json"):
                st.json(msg["structured_json"])

prompt = st.chat_input("Ask a question about Drive-Safe Essential or Comprehensive...")
if not prompt and st.session_state.queued_prompt:
    prompt = st.session_state.queued_prompt
    st.session_state.queued_prompt = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Checking policy documents..."):
            verified = chatbot.ask(prompt)
        resp = verified.response
        st.markdown(resp.reply)

        if not resp.is_supported:
            st.caption("Status: Not available in policy documents (`is_supported: false`)")

        if resp.source_quote:
            with st.expander("View Policy Reference"):
                if verified.policy_references:
                    st.caption(" • ".join(verified.policy_references))
                st.markdown(f"> {resp.source_quote}")

        structured_dict = resp.model_dump()
        if show_json:
            st.json(structured_dict)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": resp.reply,
            "source_quote": resp.source_quote,
            "is_supported": resp.is_supported,
            "policy_references": verified.policy_references,
            "structured_json": structured_dict,
        }
    )
