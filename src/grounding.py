"""Structured output schema and strict verbatim grounding verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from src.retriever import RetrievedChunk


UNSUPPORTED_FALLBACK_REPLY = (
    "I'm sorry, I could not find that information in the provided Drive-Safe Essential "
    "or Drive-Safe Comprehensive policy documents."
)


class PolicyResponse(BaseModel):
    """Exact structured output schema required by the assignment."""

    reply: str = Field(
        description="Simple, customer-friendly answer grounded strictly in the retrieved policy extracts."
    )
    source_quote: str = Field(
        default="",
        description="Exact verbatim extract from the policy document supporting the answer. Empty if unsupported.",
    )
    is_supported: bool = Field(
        description="True only if the retrieved policy text explicitly supports the answer; otherwise False."
    )


@dataclass(frozen=True)
class VerifiedResponse:
    """Verified chatbot response plus citation metadata for display."""

    response: PolicyResponse
    policy_references: list[str]
    standalone_query: str
    verification_status: str  # "verified_exact" | "verified_normalized" | "unsupported" | "rejected_ungrounded"


def _normalize_for_match(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and normalize smart quotes, mapping indices back to original text."""
    out_chars: list[str] = []
    index_map: list[int] = []
    prev_space = True

    quote_map = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }

    for idx, ch in enumerate(text):
        mapped = quote_map.get(ch, ch)
        if mapped.isspace():
            if not prev_space:
                out_chars.append(" ")
                index_map.append(idx)
                prev_space = True
        else:
            out_chars.append(mapped.lower())
            index_map.append(idx)
            prev_space = False

    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        index_map.pop()

    return "".join(out_chars), index_map


def find_verbatim_match(quote: str, retrieved: list[RetrievedChunk]) -> tuple[str | None, RetrievedChunk | None, str]:
    """Locate ``quote`` inside retrieved policy chunks.

    Returns ``(matched_verbatim_text, matched_chunk, status)``.
    """
    cleaned_quote = quote.strip().strip('"').strip("'")
    if not cleaned_quote:
        return None, None, "empty"

    # 1. Exact substring check first
    for item in retrieved:
        if cleaned_quote in item.chunk.text:
            return cleaned_quote, item, "verified_exact"

    # 2. Whitespace/case/smart-quote normalized match, snapping back to exact chunk substring
    norm_quote, _ = _normalize_for_match(cleaned_quote)
    if len(norm_quote) >= 12:
        for item in retrieved:
            norm_chunk, idx_map = _normalize_for_match(item.chunk.text)
            pos = norm_chunk.find(norm_quote)
            if pos != -1:
                orig_start = idx_map[pos]
                end_norm_idx = min(pos + len(norm_quote) - 1, len(idx_map) - 1)
                orig_end = idx_map[end_norm_idx] + 1
                verbatim = item.chunk.text[orig_start:orig_end].strip()
                return verbatim, item, "verified_normalized"

    # 3. Support ellipsis-joined multi-part extracts ("clause A ... clause B") if every segment exists
    if "..." in cleaned_quote or "…" in cleaned_quote:
        parts = [p.strip() for p in re.split(r"\.\.\.|…", cleaned_quote) if len(p.strip()) >= 12]
        if parts:
            matched_parts: list[str] = []
            first_chunk: RetrievedChunk | None = None
            all_matched = True
            for part in parts:
                seg_text, seg_chunk, _ = find_verbatim_match(part, retrieved)
                if seg_text and seg_chunk:
                    matched_parts.append(seg_text)
                    if first_chunk is None:
                        first_chunk = seg_chunk
                else:
                    all_matched = False
                    break
            if all_matched and matched_parts and first_chunk is not None:
                return " ... ".join(matched_parts), first_chunk, "verified_normalized"

    return None, None, "not_found"


def verify_and_enforce_grounding(
    candidate: PolicyResponse,
    retrieved: list[RetrievedChunk],
    standalone_query: str,
) -> VerifiedResponse:
    """Enforce hallucination control on the model's structured output."""
    if not candidate.is_supported:
        reply = candidate.reply.strip() or UNSUPPORTED_FALLBACK_REPLY
        return VerifiedResponse(
            response=PolicyResponse(reply=reply, source_quote="", is_supported=False),
            policy_references=[],
            standalone_query=standalone_query,
            verification_status="unsupported",
        )

    matched_text, matched_chunk, status = find_verbatim_match(candidate.source_quote, retrieved)
    if matched_text is None or matched_chunk is None:
        # Reject ungrounded / fabricated quotes rather than letting a hallucinated answer pass
        return VerifiedResponse(
            response=PolicyResponse(
                reply=UNSUPPORTED_FALLBACK_REPLY,
                source_quote="",
                is_supported=False,
            ),
            policy_references=[],
            standalone_query=standalone_query,
            verification_status="rejected_ungrounded",
        )

    # Collect unique policy references for display in "View Policy Reference"
    refs: list[str] = []
    primary_ref = (
        f"{matched_chunk.chunk.policy_name} — Page {matched_chunk.chunk.page_number} "
        f"({matched_chunk.chunk.section_heading})"
    )
    refs.append(primary_ref)

    return VerifiedResponse(
        response=PolicyResponse(
            reply=candidate.reply.strip(),
            source_quote=matched_text,
            is_supported=True,
        ),
        policy_references=refs,
        standalone_query=standalone_query,
        verification_status=status,
    )
