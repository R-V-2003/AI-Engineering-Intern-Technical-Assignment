"""Standalone Flask web UI for the Drive-Safe Motor Insurance Chatbot.

Run locally:
    python web_app.py

Run in production (e.g. Render / Railway):
    gunicorn web_app:app
"""

from __future__ import annotations

import os
import secrets
from threading import Lock

from flask import Flask, jsonify, render_template_string, request, session

from src.chatbot import PolicyChatbot
from src.config import get_settings
from src.llm_client import create_llm_client
from src.memory import ConversationMemory
from src.pdf_loader import load_policy_corpus
from src.retriever import PolicyRetriever


app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(24)

_SETTINGS = get_settings()
_CHUNKS, _POLICIES = load_policy_corpus(_SETTINGS.data_dir, knowledge_file=_SETTINGS.knowledge_file)
_RETRIEVER = PolicyRetriever(_CHUNKS)
_LLM = None
_LLM_LOCK = Lock()

_SESSIONS: dict[str, ConversationMemory] = {}
_SESSIONS_LOCK = Lock()


def _get_llm():
    """Lazily initialize the LLM client so the web server boots cleanly even before env keys are set."""
    global _LLM
    if _LLM is not None:
        return _LLM
    with _LLM_LOCK:
        if _LLM is None:
            _LLM = create_llm_client(get_settings())
        return _LLM

MANDATORY_PROMPTS = [
    ("Turn 1 · 1600cc Deductible", "Hi, I have a 1600cc car. What will my compulsory deductible be?"),
    ("Turn 2 · 2200cc Follow-up", "And what if it were a 2200cc car?"),
    ("Turn 3 · Reduce Premium", "Is there an option to reduce my annual premium?"),
    (
        "Turn 4 · ₹2,500 Voluntary",
        "If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?",
    ),
    (
        "Turn 5 · Laptop Theft",
        "Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?",
    ),
    ("Turn 6 · Zero Dep Essential", "Can I add Zero Depreciation to the Essential plan instead?"),
    (
        "Unsupported · Out-of-Scope",
        "What is Drive-Safe's claim settlement ratio and the exact annual premium price in rupees for a 1600cc car?",
    ),
]


def _get_session_memory() -> ConversationMemory:
    sid = session.get("sid")
    if not sid:
        sid = secrets.token_hex(16)
        session["sid"] = sid
    with _SESSIONS_LOCK:
        mem = _SESSIONS.get(sid)
        if mem is None:
            mem = ConversationMemory(max_history_turns=_SETTINGS.max_history_turns)
            _SESSIONS[sid] = mem
        return mem


def _build_chatbot() -> PolicyChatbot:
    return PolicyChatbot(
        retriever=_RETRIEVER,
        llm=_get_llm(),
        memory=_get_session_memory(),
        loaded_policies=_POLICIES,
        top_k=_SETTINGS.top_k_chunks,
    )


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Drive-Safe Policy Assistant · AI Motor Insurance Chatbot</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #f4f7fb;
      --surface: #ffffff;
      --surface-soft: #f8fafc;
      --sidebar: #0b1220;
      --sidebar-card: #131d31;
      --sidebar-border: #22304a;
      --sidebar-text: #e2e8f0;
      --sidebar-muted: #94a3b8;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --primary-soft: #eff6ff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --green-bg: #ecfdf5;
      --green-border: #a7f3d0;
      --green-fg: #065f46;
      --amber-bg: #fffbeb;
      --amber-border: #fde68a;
      --amber-fg: #92400e;
      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
      --shadow-md: 0 10px 28px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    body {
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      overflow: hidden;
    }

    /* Sidebar */
    .sidebar {
      width: 310px;
      flex-shrink: 0;
      background: linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
      color: var(--sidebar-text);
      padding: 20px 18px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      overflow-y: auto;
      border-right: 1px solid var(--sidebar-border);
      transition: transform 0.22s ease;
      z-index: 30;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--sidebar-border);
    }
    .brand-icon {
      width: 38px;
      height: 38px;
      border-radius: 10px;
      background: linear-gradient(135deg, #2563eb, #0ea5e9);
      display: grid;
      place-items: center;
      font-size: 19px;
      box-shadow: 0 6px 14px rgba(37, 99, 235, 0.35);
    }
    .brand-title { font-weight: 700; font-size: 15px; color: #fff; line-height: 1.2; }
    .brand-sub { font-size: 11.5px; color: var(--sidebar-muted); margin-top: 2px; }

    .side-label {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--sidebar-muted);
      margin: 4px 0 -4px;
    }
    .kb-card {
      background: var(--sidebar-card);
      border: 1px solid var(--sidebar-border);
      border-radius: 12px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 7px;
      font-size: 12.5px;
    }
    .kb-item {
      display: flex;
      align-items: center;
      gap: 8px;
      color: #f1f5f9;
      font-weight: 500;
    }
    .kb-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
      flex-shrink: 0;
    }
    .kb-meta {
      margin-top: 2px;
      padding-top: 8px;
      border-top: 1px solid var(--sidebar-border);
      color: var(--sidebar-muted);
      font-size: 11.5px;
      display: flex;
      justify-content: space-between;
    }

    .side-actions {
      display: grid;
      gap: 8px;
    }
    .btn {
      width: 100%;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--sidebar-border);
      background: var(--sidebar-card);
      color: #f1f5f9;
      cursor: pointer;
      text-align: left;
      font-size: 12.5px;
      font-weight: 500;
      font-family: inherit;
      transition: all 0.15s ease;
    }
    .btn:hover:not(:disabled) {
      background: #1c2a44;
      border-color: #3b4f74;
      transform: translateY(-1px);
    }
    .btn:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-primary {
      background: linear-gradient(135deg, #2563eb, #1d4ed8);
      border-color: #2563eb;
      text-align: center;
      font-weight: 600;
      color: #fff;
      box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
    }
    .btn-primary:hover:not(:disabled) {
      background: linear-gradient(135deg, #1d4ed8, #1e40af);
      border-color: #1d4ed8;
    }
    .btn-suite {
      background: rgba(16, 185, 129, 0.12);
      border-color: rgba(16, 185, 129, 0.35);
      color: #6ee7b7;
      text-align: center;
      font-weight: 600;
    }
    .btn-suite:hover:not(:disabled) {
      background: rgba(16, 185, 129, 0.2);
      border-color: rgba(16, 185, 129, 0.55);
    }
    .prompt-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .prompt-btn {
      font-size: 12px;
      padding: 8px 10px;
      line-height: 1.35;
    }

    /* Workspace */
    .workspace {
      flex: 1;
      display: flex;
      flex-direction: column;
      height: 100vh;
      min-width: 0;
    }
    .topbar {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      box-shadow: var(--shadow-sm);
    }
    .topbar-left {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .menu-toggle {
      display: none;
      border: 1px solid var(--border);
      background: var(--surface-soft);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 16px;
      cursor: pointer;
    }
    .topbar h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .topbar p {
      margin: 2px 0 0;
      font-size: 12.5px;
      color: var(--muted);
    }
    .status-chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      font-weight: 600;
      color: var(--green-fg);
      background: var(--green-bg);
      border: 1px solid var(--green-border);
      padding: 5px 10px;
      border-radius: 999px;
      white-space: nowrap;
    }

    .chat-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 22px 24px;
      display: flex;
      flex-direction: column;
    }
    .chat-inner {
      width: 100%;
      max-width: 860px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    /* Welcome Hero */
    .welcome-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px 22px;
      box-shadow: var(--shadow-sm);
    }
    .welcome-card h2 {
      margin: 0 0 6px;
      font-size: 16px;
      font-weight: 700;
    }
    .welcome-card p {
      margin: 0 0 14px;
      font-size: 13.5px;
      color: var(--muted);
      line-height: 1.5;
    }
    .starter-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }
    .starter-chip {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      text-align: left;
      font-family: inherit;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .starter-chip:hover {
      border-color: var(--primary);
      background: var(--primary-soft);
      transform: translateY(-1px);
    }
    .starter-title {
      font-size: 12px;
      font-weight: 600;
      color: var(--primary);
      margin-bottom: 3px;
    }
    .starter-text {
      font-size: 12.5px;
      color: var(--text);
      line-height: 1.35;
    }

    /* Chat Messages */
    .msg-row {
      display: flex;
      gap: 10px;
      align-items: flex-start;
      animation: fadeUp 0.18s ease-out;
    }
    .msg-row.user { justify-content: flex-end; }
    .avatar {
      width: 32px;
      height: 32px;
      border-radius: 10px;
      display: grid;
      place-items: center;
      font-size: 12px;
      font-weight: 700;
      flex-shrink: 0;
      margin-top: 2px;
    }
    .avatar.assistant {
      background: #0f172a;
      color: #fff;
    }
    .msg {
      max-width: 78%;
      padding: 13px 16px;
      border-radius: 14px;
      font-size: 14px;
      line-height: 1.55;
      box-shadow: var(--shadow-sm);
    }
    .msg.user {
      background: linear-gradient(135deg, #2563eb, #1d4ed8);
      color: #ffffff;
      border-bottom-right-radius: 4px;
    }
    .msg.assistant {
      background: var(--surface);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
      width: 100%;
    }
    .msg-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 11.5px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
    }
    .pill.supported {
      background: var(--green-bg);
      color: var(--green-fg);
      border: 1px solid var(--green-border);
    }
    .pill.unsupported {
      background: var(--amber-bg);
      color: var(--amber-fg);
      border: 1px solid var(--amber-border);
    }
    .reply-body {
      color: var(--text);
      white-space: pre-wrap;
    }

    /* Expandable Reference & JSON */
    details.ref-box {
      margin-top: 11px;
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    details.ref-box summary {
      cursor: pointer;
      padding: 9px 12px;
      font-size: 12.5px;
      font-weight: 600;
      color: var(--primary-hover);
      user-select: none;
      list-style: none;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    details.ref-box summary::-webkit-details-marker { display: none; }
    details.ref-box summary::after {
      content: "Expand ▾";
      font-size: 11.5px;
      color: var(--muted);
      font-weight: 500;
    }
    details.ref-box[open] summary::after { content: "Hide ▴"; }
    .ref-content {
      padding: 0 12px 12px;
      border-top: 1px solid var(--border);
    }
    .ref-meta {
      margin-top: 8px;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
    }
    blockquote {
      margin: 8px 0 0;
      padding: 10px 12px;
      border-left: 3px solid var(--primary);
      background: #ffffff;
      border-radius: 6px;
      white-space: pre-wrap;
      font-size: 12.5px;
      line-height: 1.5;
      color: #1e293b;
    }
    .json-wrap {
      position: relative;
      margin-top: 8px;
    }
    .copy-btn {
      position: absolute;
      top: 8px;
      right: 8px;
      background: #1e293b;
      color: #e2e8f0;
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 11px;
      cursor: pointer;
      font-family: inherit;
    }
    .copy-btn:hover { background: #334155; }
    pre {
      margin: 0;
      padding: 12px;
      background: #0f172a;
      color: #e2e8f0;
      border-radius: 8px;
      overflow-x: auto;
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;
      font-size: 12px;
      line-height: 1.45;
    }

    /* Typing Indicator */
    .typing {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
      font-size: 13px;
    }
    .dots span {
      display: inline-block;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--primary);
      margin-right: 3px;
      animation: bounce 1.1s infinite ease-in-out;
    }
    .dots span:nth-child(2) { animation-delay: 0.15s; }
    .dots span:nth-child(3) { animation-delay: 0.3s; }

    /* Composer */
    .composer-shell {
      background: var(--surface);
      border-top: 1px solid var(--border);
      padding: 14px 24px 18px;
    }
    .composer {
      max-width: 860px;
      margin: 0 auto;
      display: flex;
      gap: 10px;
      align-items: center;
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 6px 6px 6px 14px;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    .composer:focus-within {
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
      background: #fff;
    }
    .composer input {
      flex: 1;
      border: none;
      background: transparent;
      font-size: 14px;
      font-family: inherit;
      color: var(--text);
      outline: none;
      padding: 8px 0;
    }
    .composer button {
      padding: 10px 18px;
      border-radius: 10px;
      border: none;
      background: var(--primary);
      color: #fff;
      font-weight: 600;
      font-size: 13.5px;
      font-family: inherit;
      cursor: pointer;
      transition: background 0.15s;
    }
    .composer button:hover:not(:disabled) { background: var(--primary-hover); }
    .composer button:disabled { opacity: 0.6; cursor: wait; }
    .footnote {
      max-width: 860px;
      margin: 6px auto 0;
      font-size: 11.5px;
      color: var(--muted);
      text-align: center;
    }

    .backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.45);
      z-index: 20;
    }

    @keyframes fadeUp {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
    @keyframes bounce {
      0%, 80%, 100% { transform: scale(0.75); opacity: 0.45; }
      40% { transform: scale(1.1); opacity: 1; }
    }

    @media (max-width: 900px) {
      .sidebar {
        position: fixed;
        top: 0;
        left: 0;
        bottom: 0;
        transform: translateX(-100%);
      }
      .sidebar.open { transform: translateX(0); }
      .backdrop.open { display: block; }
      .menu-toggle { display: inline-flex; }
      .starter-grid { grid-template-columns: 1fr; }
      .msg { max-width: 92%; }
      .status-chip { display: none; }
      .topbar, .chat-scroll, .composer-shell { padding-left: 14px; padding-right: 14px; }
    }
  </style>
</head>
<body>
  <div class="backdrop" id="backdrop" onclick="toggleSidebar(false)"></div>

  <aside class="sidebar" id="sidebar">
    <div class="brand">
      <div class="brand-icon">🚗</div>
      <div>
        <div class="brand-title">Drive-Safe AI</div>
        <div class="brand-sub">Policy Grounded Assistant</div>
      </div>
    </div>

    <div class="side-label">Knowledge Base</div>
    <div class="kb-card">
      {% for p in policies %}
      <div class="kb-item"><span class="kb-dot"></span><span>{{ p }}</span></div>
      {% endfor %}
      <div class="kb-meta">
        <span>Source: knowledge.md</span>
        <span>{{ chunk_count }} sections</span>
      </div>
    </div>

    <div class="side-actions">
      <button class="btn btn-primary" id="resetBtn" onclick="resetChat()">↺ New Conversation</button>
      <button class="btn btn-suite" id="runSuiteBtn" onclick="runMandatorySuite()">▶ Run 6-Turn Mandatory Test</button>
    </div>

    <div class="side-label">Test Prompts</div>
    <div class="prompt-list">
      {% for label, q in prompts %}
      <button class="btn prompt-btn" onclick='sendQuestion({{ q|tojson }}); toggleSidebar(false);'>{{ label }}</button>
      {% endfor %}
    </div>
  </aside>

  <section class="workspace">
    <header class="topbar">
      <div class="topbar-left">
        <button class="menu-toggle" onclick="toggleSidebar(true)" aria-label="Open menu">☰</button>
        <div>
          <h1>Drive-Safe Motor Insurance Assistant</h1>
          <p>Grounded answers strictly from Drive-Safe Essential &amp; Drive-Safe Comprehensive</p>
        </div>
      </div>
      <div class="status-chip">✓ Verbatim Grounding Active</div>
    </header>

    <div class="chat-scroll" id="chatScroll">
      <div class="chat-inner" id="chatBox">
        <div class="welcome-card" id="welcomeCard">
          <h2>Ask about your Drive-Safe motor insurance policy</h2>
          <p>
            Every answer retains multi-turn context, distinguishes between <strong>Drive-Safe Essential</strong>
            and <strong>Drive-Safe Comprehensive</strong>, and includes an expandable <strong>View Policy Reference</strong>
            with the exact policy wording.
          </p>
          <div class="starter-grid">
            <button class="starter-chip" onclick='sendQuestion("Hi, I have a 1600cc car. What will my compulsory deductible be?")'>
              <div class="starter-title">Deductibles</div>
              <div class="starter-text">What is the compulsory deductible for a 1600cc car?</div>
            </button>
            <button class="starter-chip" onclick='sendQuestion("Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?")'>
              <div class="starter-title">Exclusions</div>
              <div class="starter-text">Does Comprehensive cover a stolen laptop after a break-in?</div>
            </button>
            <button class="starter-chip" onclick='sendQuestion("Can I add Zero Depreciation to the Essential plan instead?")'>
              <div class="starter-title">Plan Comparison</div>
              <div class="starter-text">Can I add Zero Depreciation to Drive-Safe Essential?</div>
            </button>
          </div>
        </div>
      </div>
    </div>

    <div class="composer-shell">
      <form class="composer" onsubmit="handleSubmit(event)">
        <input id="questionInput" type="text" placeholder="Ask about deductibles, add-ons, exclusions, or claim timelines..." autocomplete="off" />
        <button id="sendBtn" type="submit">Send</button>
      </form>
      <div class="footnote">Answers strictly from policy documents · Hallucination verification enabled</div>
    </div>
  </section>

  <script>
    const chatScroll = document.getElementById("chatScroll");
    const chatBox = document.getElementById("chatBox");
    const inputEl = document.getElementById("questionInput");
    const sendBtn = document.getElementById("sendBtn");
    const runSuiteBtn = document.getElementById("runSuiteBtn");
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("backdrop");

    const SUITE_QUESTIONS = {{ prompts[:6]|map(attribute=1)|list|tojson }};
    let isBusy = false;

    function toggleSidebar(open) {
      sidebar.classList.toggle("open", open);
      backdrop.classList.toggle("open", open);
    }

    function scrollToBottom() {
      chatScroll.scrollTop = chatScroll.scrollHeight;
    }

    function appendTyping() {
      const row = document.createElement("div");
      row.className = "msg-row assistant";
      row.id = "typingRow";

      const av = document.createElement("div");
      av.className = "avatar assistant";
      av.textContent = "DS";
      row.appendChild(av);

      const bubble = document.createElement("div");
      bubble.className = "msg assistant";
      bubble.innerHTML = '<div class="typing"><div class="dots"><span></span><span></span><span></span></div><span>Checking policy clauses...</span></div>';
      row.appendChild(bubble);

      chatBox.appendChild(row);
      scrollToBottom();
    }

    function removeTyping() {
      const el = document.getElementById("typingRow");
      if (el) el.remove();
    }

    function appendMessage(role, text, data = null) {
      const welcome = document.getElementById("welcomeCard");
      if (welcome) welcome.style.display = "none";

      const row = document.createElement("div");
      row.className = "msg-row " + role;

      if (role === "assistant") {
        const av = document.createElement("div");
        av.className = "avatar assistant";
        av.textContent = "DS";
        row.appendChild(av);
      }

      const bubble = document.createElement("div");
      bubble.className = "msg " + role;

      if (role === "user") {
        bubble.textContent = text;
      } else {
        const resp = data.structured_response;

        const header = document.createElement("div");
        header.className = "msg-header";
        const pill = document.createElement("span");
        pill.className = "pill " + (resp.is_supported ? "supported" : "unsupported");
        pill.textContent = resp.is_supported ? "✓ Grounded in Policy" : "⚠ Not Available in Policy";
        header.appendChild(pill);
        bubble.appendChild(header);

        const body = document.createElement("div");
        body.className = "reply-body";
        body.textContent = resp.reply;
        bubble.appendChild(body);

        if (resp.source_quote) {
          const refDetails = document.createElement("details");
          refDetails.className = "ref-box";
          const summary = document.createElement("summary");
          summary.textContent = "View Policy Reference";
          refDetails.appendChild(summary);

          const refContent = document.createElement("div");
          refContent.className = "ref-content";

          if (data.policy_references && data.policy_references.length) {
            const meta = document.createElement("div");
            meta.className = "ref-meta";
            meta.textContent = data.policy_references.join(" • ");
            refContent.appendChild(meta);
          }

          const quote = document.createElement("blockquote");
          quote.textContent = resp.source_quote;
          refContent.appendChild(quote);
          refDetails.appendChild(refContent);
          bubble.appendChild(refDetails);
        }

        const jsonDetails = document.createElement("details");
        jsonDetails.className = "ref-box";
        const jsonSummary = document.createElement("summary");
        jsonSummary.textContent = "Structured JSON Output";
        jsonDetails.appendChild(jsonSummary);

        const jsonContent = document.createElement("div");
        jsonContent.className = "ref-content";
        const wrap = document.createElement("div");
        wrap.className = "json-wrap";

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-btn";
        copyBtn.textContent = "Copy";
        const jsonText = JSON.stringify(resp, null, 2);
        copyBtn.onclick = () => {
          navigator.clipboard.writeText(jsonText);
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
        };
        wrap.appendChild(copyBtn);

        const pre = document.createElement("pre");
        pre.textContent = jsonText;
        wrap.appendChild(pre);
        jsonContent.appendChild(wrap);
        jsonDetails.appendChild(jsonContent);
        bubble.appendChild(jsonDetails);
      }

      row.appendChild(bubble);
      chatBox.appendChild(row);
      scrollToBottom();
    }

    function setBusy(busy) {
      isBusy = busy;
      sendBtn.disabled = busy;
      runSuiteBtn.disabled = busy;
      inputEl.disabled = busy;
    }

    async function sendQuestion(question) {
      const q = (question || "").trim();
      if (!q || isBusy) return;
      appendMessage("user", q);
      inputEl.value = "";
      setBusy(true);
      appendTyping();
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: q }),
        });
        const data = await res.json();
        removeTyping();
        if (!res.ok) throw new Error(data.error || "Request failed");
        appendMessage("assistant", data.structured_response.reply, data);
      } catch (err) {
        removeTyping();
        appendMessage("assistant", "", {
          structured_response: {
            reply: "Error: " + err.message,
            source_quote: "",
            is_supported: false
          },
          policy_references: []
        });
      } finally {
        setBusy(false);
        inputEl.focus();
      }
    }

    async function runMandatorySuite() {
      if (isBusy) return;
      toggleSidebar(false);
      await resetChat();
      for (const q of SUITE_QUESTIONS) {
        await sendQuestion(q);
      }
    }

    function handleSubmit(e) {
      e.preventDefault();
      sendQuestion(inputEl.value);
    }

    async function resetChat() {
      await fetch("/api/reset", { method: "POST" });
      chatBox.innerHTML = "";
      const card = document.createElement("div");
      card.className = "welcome-card";
      card.id = "welcomeCard";
      card.innerHTML = `
        <h2>Conversation reset</h2>
        <p>Ask any question about <strong>Drive-Safe Essential</strong> or <strong>Drive-Safe Comprehensive</strong>, or click a test prompt on the left.</p>
      `;
      chatBox.appendChild(card);
    }
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        policies=_POLICIES,
        chunk_count=len(_CHUNKS),
        prompts=MANDATORY_PROMPTS,
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok", "policies": _POLICIES, "chunks": len(_CHUNKS)})


@app.post("/api/chat")
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    try:
        bot = _build_chatbot()
        verified = bot.ask(message)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify(
        {
            "structured_response": verified.response.model_dump(),
            "policy_references": verified.policy_references,
            "verification_status": verified.verification_status,
            "standalone_query": verified.standalone_query,
        }
    )


@app.post("/api/reset")
def api_reset():
    _get_session_memory().clear()
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    app.run(host=host, port=port, debug=False)
