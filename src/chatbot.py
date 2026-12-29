"""Main conversational policy chatbot orchestrator."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import Settings, get_settings
from src.grounding import PolicyResponse, VerifiedResponse, verify_and_enforce_grounding
from src.llm_client import LLMClient, create_llm_client
from src.memory import ConversationMemory
from src.pdf_loader import load_policy_corpus
from src.retriever import PolicyRetriever, RetrievedChunk


ANSWER_SYSTEM_PROMPT = """You are a helpful, accurate customer support assistant for Drive-Safe motor insurance.
You have access ONLY to excerpts from two policy documents:
- Drive-Safe Essential
- Drive-Safe Comprehensive

Strict Rules:
1. Answer ONLY using facts explicitly stated in the retrieved policy excerpts below and the current conversation context.
2. NEVER guess, assume, extrapolate, or use outside insurance knowledge.
3. Clearly distinguish between "Drive-Safe Essential" and "Drive-Safe Comprehensive" whenever a rule, coverage, exclusion, or add-on differs between plans.
4. Write `reply` in simple, polite, customer-friendly language.
5. Set `is_supported` to true ONLY if the retrieved excerpts explicitly support your answer. Set `is_supported` to false if the information is missing or unavailable in the excerpts, and clearly state in `reply` that the policy documents do not contain that information.
6. When `is_supported` is true, copy an EXACT verbatim substring from one of the retrieved policy excerpts into `source_quote` (do NOT alter punctuation, wording, or numbers inside `source_quote`). When `is_supported` is false, set `source_quote` to ""."""


def format_retrieved_context(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit plan/page labels for the LLM."""
    if not retrieved:
        return "(No policy excerpts retrieved.)"
    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        blocks.append(
            f"--- Excerpt {idx} | Policy: {c.policy_name} | Page: {c.page_number} | Section: {c.section_heading} ---\n"
            f"{c.text}"
        )
    return "\n\n".join(blocks)


@dataclass
class PolicyChatbot:
    """Coordinates retrieval, conversational memory, structured generation, and grounding."""

    retriever: PolicyRetriever
    llm: LLMClient
    memory: ConversationMemory
    loaded_policies: list[str]
    top_k: int = 6

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "PolicyChatbot":
        """Build a ready-to-use PolicyChatbot from environment configuration."""
        cfg = settings or get_settings()
        chunks, policy_names = load_policy_corpus(cfg.data_dir, knowledge_file=cfg.knowledge_file)
        retriever = PolicyRetriever(chunks)
        llm = create_llm_client(cfg)
        memory = ConversationMemory(max_history_turns=cfg.max_history_turns)
        return cls(
            retriever=retriever,
            llm=llm,
            memory=memory,
            loaded_policies=policy_names,
            top_k=cfg.top_k_chunks,
        )

    def reset_conversation(self) -> None:
        """Clear conversational memory."""
        self.memory.clear()

    def ask(self, user_message: str) -> VerifiedResponse:
        """Process one customer turn and return a verified, grounded response."""
        cleaned_message = user_message.strip()
        if not cleaned_message:
            raise ValueError("Customer message cannot be empty.")

        self.memory.add_user_message(cleaned_message)

        standalone_query = self.memory.contextualize_query(cleaned_message, llm=self.llm)
        retrieved = self.retriever.retrieve(standalone_query, top_k=self.top_k)

        history_block = self.memory.format_history(exclude_last_user=True)
        context_block = format_retrieved_context(retrieved)

        user_prompt = (
            f"Conversation History:\n{history_block}\n\n"
            f"Current Customer Question: {cleaned_message}\n"
            f"Resolved Standalone Query: {standalone_query}\n\n"
            f"Retrieved Policy Excerpts:\n{context_block}\n\n"
            "Return the structured JSON response."
        )

        candidate = self.llm.generate_structured(
            system_prompt=ANSWER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=PolicyResponse,
            temperature=0.0,
        )
        verified = verify_and_enforce_grounding(
            candidate=candidate,
            retrieved=retrieved,
            standalone_query=standalone_query,
        )

        self.memory.add_assistant_message(
            content=verified.response.reply,
            source_quote=verified.response.source_quote,
            is_supported=verified.response.is_supported,
            policy_reference="; ".join(verified.policy_references),
        )
        return verified
