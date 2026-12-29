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
_LLM = create_llm_client(_SETTINGS)

_SESSIONS: dict[str, ConversationMemory] = {}
_SESSIONS_LOCK = Lock()

MANDATORY_PROMPTS = [
    ("Turn 1 (1600cc)", "Hi, I have a 1600cc car. What will my compulsory deductible be?"),
    ("Turn 2 (2200cc)", "And what if it were a 2200cc car?"),
    ("Turn 3 (Reduce Premium)", "Is there an option to reduce my annual premium?"),
    (
        "Turn 4 (₹2,500 Voluntary)",
        "If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?",
    ),
    (
        "Turn 5 (Laptop Theft)",
        "Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?",
    ),
    ("Turn 6 (Zero Dep Essential)", "Can I add Zero Depreciation to the Essential plan instead?"),
    (
        "Unsupported Test",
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
        llm=_LLM,
        memory=_get_session_memory(),
        loaded_policies=_POLICIES,
        top_k=_SETTINGS.top_k_chunks,
    )


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Drive-Safe Motor Insurance Assistant</title>
  <style>
    :root {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --sidebar: #0f172a;
      --sidebar-text: #e2e8f0;
      --accent: #2563eb;
      --accent-dark: #1d4ed8;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --green-bg: #dcfce7;
      --green-fg: #166534;
      --amber-bg: #fef3c7;
      --amber-fg: #92400e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
    }
    .sidebar {
      width: 290px;
      background: var(--sidebar);
      color: var(--sidebar-text);
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      overflow-y: auto;
    }
    .sidebar h2 {
      margin: 0;
      font-size: 16px;
      color: #ffffff;
    }
    .badge {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 13px;
      line-height: 1.4;
    }
    .btn {
      width: 100%;
      padding: 9px 12px;
      border-radius: 8px;
      border: 1px solid #334155;
      background: #1e293b;
      color: #f8fafc;
      cursor: pointer;
      text-align: left;
      font-size: 13px;
      transition: background 0.15s;
    }
    .btn:hover { background: #334155; }
    .btn-primary {
      background: var(--accent);
      border-color: var(--accent);
      text-align: center;
      font-weight: 600;
    }
    .btn-primary:hover { background: var(--accent-dark); }
    .main {
      flex: 1;
      display: flex;
      flex-direction: column;
      max-width: 960px;
      margin: 0 auto;
      width: 100%;
      padding: 18px 22px;
      height: 100vh;
    }
    header {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
      margin-bottom: 12px;
    }
    header h1 { margin: 0 0 4px; font-size: 20px; }
    header p { margin: 0; font-size: 13px; color: var(--muted); }
    .chat-box {
      flex: 1;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .msg {
      max-width: 82%;
      padding: 12px 14px;
      border-radius: 12px;
      font-size: 14.5px;
      line-height: 1.5;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--accent);
      color: #ffffff;
    }
    .msg.assistant {
      align-self: flex-start;
      background: #f8fafc;
      border: 1px solid var(--border);
    }
    .pill {
      display: inline-block;
      font-size: 11.5px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      margin-bottom: 6px;
    }
    .pill.supported { background: var(--green-bg); color: var(--green-fg); }
    .pill.unsupported { background: var(--amber-bg); color: var(--amber-fg); }
    details {
      margin-top: 10px;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 13px;
    }
    summary {
      cursor: pointer;
      font-weight: 600;
      color: var(--accent-dark);
    }
    blockquote {
      margin: 8px 0 0;
      padding: 8px 10px;
      border-left: 3px solid var(--accent);
      background: #f8fafc;
      white-space: pre-wrap;
      font-size: 13px;
      color: #1e293b;
    }
    pre {
      margin: 8px 0 0;
      padding: 8px;
      background: #0f172a;
      color: #e2e8f0;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 12px;
    }
    .composer {
      display: flex;
      gap: 10px;
      margin-top: 12px;
    }
    .composer input {
      flex: 1;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      font-size: 14.5px;
      outline: none;
    }
    .composer input:focus { border-color: var(--accent); }
    .composer button {
      padding: 12px 20px;
      border-radius: 10px;
      border: none;
      background: var(--accent);
      color: #fff;
      font-weight: 600;
      cursor: pointer;
    }
    .composer button:disabled { opacity: 0.6; cursor: wait; }
    @media (max-width: 820px) {
      body { flex-direction: column; height: auto; min-height: 100vh; }
      .sidebar { width: 100%; }
      .main { height: 80vh; }
    }
  </style>
</head>
<body>
  <aside class="sidebar">
    <h2>Policy Knowledge Base</h2>
    <div class="badge">
      {% for p in policies %}
      <div>✓ {{ p }}</div>
      {% endfor %}
      <div style="margin-top:6px; color:#94a3b8;">Indexed chunks: {{ chunk_count }}</div>
    </div>
    <button class="btn btn-primary" onclick="resetChat()">Reset Conversation</button>
    <hr style="border:0; border-top:1px solid #334155; width:100%;" />
    <h2>Mandatory Test Prompts</h2>
    {% for label, q in prompts %}
    <button class="btn" onclick='sendQuestion({{ q|tojson }})'>{{ label }}</button>
    {% endfor %}
  </aside>

  <main class="main">
    <header>
      <h1>🚗 Drive-Safe Motor Insurance Assistant</h1>
      <p>Answers strictly from Drive-Safe Essential &amp; Drive-Safe Comprehensive policy documents with verbatim references.</p>
    </header>

    <div class="chat-box" id="chatBox">
      <div class="msg assistant">
        Ask any question about <strong>Drive-Safe Essential</strong> or <strong>Drive-Safe Comprehensive</strong>, or click a test prompt on the left.
      </div>
    </div>

    <form class="composer" onsubmit="handleSubmit(event)">
      <input id="questionInput" type="text" placeholder="Ask about deductibles, coverage, exclusions, or add-ons..." autocomplete="off" />
      <button id="sendBtn" type="submit">Send</button>
    </form>
  </main>

  <script>
    const chatBox = document.getElementById("chatBox");
    const inputEl = document.getElementById("questionInput");
    const sendBtn = document.getElementById("sendBtn");

    function appendMessage(role, text, data = null) {
      const div = document.createElement("div");
      div.className = "msg " + role;

      if (role === "user") {
        div.textContent = text;
      } else {
        const resp = data.structured_response;
        const pill = document.createElement("div");
        pill.className = "pill " + (resp.is_supported ? "supported" : "unsupported");
        pill.textContent = resp.is_supported ? "Grounded in Policy" : "Not Available in Policy";
        div.appendChild(pill);

        const replyP = document.createElement("div");
        replyP.textContent = resp.reply;
        div.appendChild(replyP);

        if (resp.source_quote) {
          const refDetails = document.createElement("details");
          const summary = document.createElement("summary");
          summary.textContent = "View Policy Reference";
          refDetails.appendChild(summary);

          if (data.policy_references && data.policy_references.length) {
            const meta = document.createElement("div");
            meta.style.marginTop = "6px";
            meta.style.color = "#475569";
            meta.textContent = data.policy_references.join(" • ");
            refDetails.appendChild(meta);
          }

          const quote = document.createElement("blockquote");
          quote.textContent = resp.source_quote;
          refDetails.appendChild(quote);
          div.appendChild(refDetails);
        }

        const jsonDetails = document.createElement("details");
        const jsonSummary = document.createElement("summary");
        jsonSummary.textContent = "Structured JSON Output";
        jsonDetails.appendChild(jsonSummary);
        const pre = document.createElement("pre");
        pre.textContent = JSON.stringify(resp, null, 2);
        jsonDetails.appendChild(pre);
        div.appendChild(jsonDetails);
      }

      chatBox.appendChild(div);
      chatBox.scrollTop = chatBox.scrollHeight;
    }

    async function sendQuestion(question) {
      const q = (question || "").trim();
      if (!q) return;
      appendMessage("user", q);
      inputEl.value = "";
      sendBtn.disabled = true;
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: q }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Request failed");
        appendMessage("assistant", data.structured_response.reply, data);
      } catch (err) {
        appendMessage("assistant", "", {
          structured_response: {
            reply: "Error: " + err.message,
            source_quote: "",
            is_supported: false
          },
          policy_references: []
        });
      } finally {
        sendBtn.disabled = false;
        inputEl.focus();
      }
    }

    function handleSubmit(e) {
      e.preventDefault();
      sendQuestion(inputEl.value);
    }

    async function resetChat() {
      await fetch("/api/reset", { method: "POST" });
      chatBox.innerHTML = '<div class="msg assistant">Conversation reset. Ask a new question about Drive-Safe policies.</div>';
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


@app.post("/api/chat")
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    bot = _build_chatbot()
    verified = bot.ask(message)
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
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
