"""Conversational memory and follow-up query contextualization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol


class TextGenerator(Protocol):
    """Minimal interface needed for LLM-assisted query rewriting."""

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        ...


@dataclass(frozen=True)
class ChatTurn:
    """One conversational turn stored in memory."""

    role: str  # "user" or "assistant"
    content: str
    source_quote: str = ""
    is_supported: bool | None = None
    policy_reference: str = ""


REWRITE_SYSTEM_PROMPT = """You rewrite follow-up customer questions into standalone search queries for motor insurance policy retrieval.
Rules:
1. Resolve pronouns and ellipses ("it", "that", "what if", "instead", "for my car") using ONLY the provided conversation history.
2. Keep every specific number, plan name (Essential / Comprehensive), or condition from the latest question and relevant prior turns.
3. Do NOT answer the question and do NOT invent any facts not in the conversation.
4. Output ONLY the single rewritten standalone question, with no explanation or quotes."""


@dataclass
class ConversationMemory:
    """Stores multi-turn chat history and resolves follow-up references for retrieval."""

    max_history_turns: int = 8
    turns: list[ChatTurn] = field(default_factory=list)

    def add_user_message(self, content: str) -> None:
        self.turns.append(ChatTurn(role="user", content=content.strip()))
        self._trim()

    def add_assistant_message(
        self,
        content: str,
        source_quote: str = "",
        is_supported: bool | None = None,
        policy_reference: str = "",
    ) -> None:
        self.turns.append(
            ChatTurn(
                role="assistant",
                content=content.strip(),
                source_quote=source_quote.strip(),
                is_supported=is_supported,
                policy_reference=policy_reference.strip(),
            )
        )
        self._trim()

    def clear(self) -> None:
        self.turns.clear()

    def format_history(self, exclude_last_user: bool = False) -> str:
        """Render conversation history cleanly for LLM prompting."""
        items = self.turns[:-1] if (exclude_last_user and self.turns and self.turns[-1].role == "user") else self.turns
        if not items:
            return "(No prior messages)"
        lines: list[str] = []
        for turn in items:
            label = "Customer" if turn.role == "user" else "Assistant"
            lines.append(f"{label}: {turn.content}")
        return "\n".join(lines)

    def contextualize_query(self, user_message: str, llm: TextGenerator | None = None) -> str:
        """Rewrite a follow-up question into a standalone query using prior turns."""
        prior_turns = [t for t in self.turns if not (t is self.turns[-1] and t.role == "user" and t.content == user_message.strip())]
        if not prior_turns:
            return user_message.strip()

        if not _needs_contextualization(user_message):
            return user_message.strip()

        if llm is not None:
            history_text = self.format_history(exclude_last_user=True)
            prompt = (
                f"Conversation history:\n{history_text}\n\n"
                f"Latest customer message: {user_message.strip()}\n\n"
                "Standalone search query:"
            )
            try:
                rewritten = llm.generate_text(REWRITE_SYSTEM_PROMPT, prompt, temperature=0.0).strip()
                if rewritten and len(rewritten) <= 300:
                    return rewritten.strip('"').strip("'")
            except Exception:
                # Fall back gracefully to deterministic contextualization
                pass

        return self._heuristic_rewrite(user_message, prior_turns)

    def _heuristic_rewrite(self, user_message: str, prior_turns: list[ChatTurn]) -> str:
        """Deterministic fallback when no LLM rewriter is used."""
        recent_user_msgs = [t.content for t in prior_turns if t.role == "user"][-2:]
        context_prefix = " ".join(recent_user_msgs).strip()
        return f"{context_prefix} {user_message}".strip()

    def _trim(self) -> None:
        max_messages = self.max_history_turns * 2
        if len(self.turns) > max_messages:
            self.turns = self.turns[-max_messages:]


def _needs_contextualization(message: str) -> bool:
    """Detect whether a message likely refers back to earlier turns."""
    lower = message.lower().strip()
    if len(lower.split()) <= 10:
        return True
    referential_markers = (
        r"\bit\b",
        r"\bthat\b",
        r"\bthis\b",
        r"\binstead\b",
        r"\bwhat if\b",
        r"\band what\b",
        r"\bmy car\b",
        r"\bin addition\b",
        r"\balso\b",
    )
    return any(re.search(pattern, lower) for pattern in referential_markers)
