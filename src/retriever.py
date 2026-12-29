"""Hybrid BM25 + TF-IDF policy retriever with plan-aware ranking."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.pdf_loader import PolicyChunk


STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
        "for", "from", "have", "hi", "how", "i", "if", "in", "is", "it", "me", "my",
        "of", "on", "or", "so", "that", "the", "there", "this", "to", "was", "were",
        "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
    }
)

# Synonym expansion helps bridge natural customer language and insurance wording
QUERY_EXPANSIONS: dict[str, list[str]] = {
    "laptop": ["personal", "belongings", "effects", "baggage", "theft", "electronics"],
    "steal": ["theft", "stolen", "burglary", "break-in", "exclusion"],
    "steals": ["theft", "stolen", "burglary", "break-in", "exclusion"],
    "reduce": ["discount", "lower", "voluntary", "deductible", "ncb", "bonus"],
    "premium": ["annual", "discount", "deductible", "ncb", "cost"],
    "zero": ["depreciation", "nil", "add-on", "addon", "rider"],
    "depreciation": ["zero", "nil", "add-on", "addon", "comprehensive", "essential"],
    "cc": ["cubic", "capacity", "engine", "1500cc", "compulsory", "deductible"],
}


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text while keeping numbers/units like 1600cc, 2,500 -> 2500 intact."""
    normalized = text.lower().replace(",", "")
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", normalized)
    if not remove_stopwords:
        return raw_tokens
    return [tok for tok in raw_tokens if tok not in STOPWORDS and len(tok) > 1]


def expand_query_tokens(tokens: list[str]) -> list[str]:
    """Append domain-relevant synonyms for stronger recall without harming precision."""
    expanded = list(tokens)
    for tok in tokens:
        if tok in QUERY_EXPANSIONS:
            expanded.extend(QUERY_EXPANSIONS[tok])
        # Handle engine cc queries like "2200cc" -> also match "1500cc", "exceeding", "cc"
        if re.fullmatch(r"\d{3,4}cc", tok):
            expanded.extend(["cc", "cubic", "capacity", "engine", "compulsory", "deductible"])
    return expanded


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved policy chunk along with its relevance score."""

    chunk: PolicyChunk
    score: float


class PolicyRetriever:
    """In-memory BM25 + TF-IDF cosine hybrid retriever over policy chunks."""

    def __init__(self, chunks: list[PolicyChunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("PolicyRetriever requires at least one PolicyChunk.")
        self.chunks = chunks
        self.k1 = k1
        self.b = b

        self._doc_tokens: list[list[str]] = [
            tokenize(f"{c.policy_name} {c.section_heading} {c.text}") for c in chunks
        ]
        self._doc_lengths = np.array([len(t) for t in self._doc_tokens], dtype=np.float64)
        self._avg_dl = float(self._doc_lengths.mean()) if len(self._doc_lengths) else 1.0

        self._vocab: dict[str, int] = {}
        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for term in set(tokens):
                if term not in self._vocab:
                    self._vocab[term] = len(self._vocab)
                df[term] += 1

        n_docs = len(chunks)
        self._idf: dict[str, float] = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        self._tfidf_idf: dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self._doc_term_freqs = [Counter(tokens) for tokens in self._doc_tokens]

        # Build dense L2-normalized TF-IDF matrix for fast cosine similarity
        self._tfidf_matrix = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for doc_idx, tf in enumerate(self._doc_term_freqs):
            for term, count in tf.items():
                col = self._vocab[term]
                self._tfidf_matrix[doc_idx, col] = (1.0 + math.log(count)) * self._tfidf_idf[term]
        norms = np.linalg.norm(self._tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._tfidf_matrix /= norms

    def retrieve(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        """Return the top_k most relevant chunks, ensuring cross-plan coverage when helpful."""
        base_tokens = tokenize(query)
        if not base_tokens:
            base_tokens = tokenize(query, remove_stopwords=False)
        query_tokens = expand_query_tokens(base_tokens)

        bm25_scores = self._score_bm25(query_tokens)
        cosine_scores = self._score_tfidf_cosine(query_tokens)

        # Normalize each non-negative signal by its max so positive matches stay > 0
        bm25_norm = _max_normalize(bm25_scores)
        cos_norm = _max_normalize(cosine_scores)
        combined = 0.65 * bm25_norm + 0.35 * cos_norm

        # Apply subtle plan preference if the user explicitly names Essential or Comprehensive
        q_lower = query.lower()
        mentions_essential = "essential" in q_lower
        mentions_comprehensive = "comprehensive" in q_lower
        if mentions_essential != mentions_comprehensive:
            target = "essential" if mentions_essential else "comprehensive"
            for idx, chunk in enumerate(self.chunks):
                if target in chunk.policy_name.lower():
                    combined[idx] *= 1.25

        ranked_indices = np.argsort(-combined)
        selected: list[RetrievedChunk] = []
        seen_ids: set[str] = set()

        for idx in ranked_indices:
            if len(selected) >= top_k:
                break
            score = float(combined[idx])
            if score <= 0.0 and selected:
                break
            chunk = self.chunks[int(idx)]
            selected.append(RetrievedChunk(chunk=chunk, score=score))
            seen_ids.add(chunk.chunk_id)

        # If query does not restrict to a single plan, ensure at least 1 chunk from each policy if available
        if mentions_essential == mentions_comprehensive and top_k >= 2:
            policies_present = {r.chunk.policy_name for r in selected}
            all_policies = {c.policy_name for c in self.chunks}
            missing = all_policies - policies_present
            for policy in sorted(missing):
                for idx in ranked_indices:
                    chunk = self.chunks[int(idx)]
                    if chunk.policy_name == policy and chunk.chunk_id not in seen_ids:
                        if len(selected) >= top_k:
                            selected[-1] = RetrievedChunk(chunk=chunk, score=float(combined[idx]))
                        else:
                            selected.append(RetrievedChunk(chunk=chunk, score=float(combined[idx])))
                        seen_ids.add(chunk.chunk_id)
                        break

        selected.sort(key=lambda r: r.score, reverse=True)
        return selected

    def _score_bm25(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        for q_term in query_tokens:
            idf = self._idf.get(q_term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self._doc_term_freqs):
                freq = tf_map.get(q_term, 0)
                if freq == 0:
                    continue
                dl = self._doc_lengths[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        return scores

    def _score_tfidf_cosine(self, query_tokens: list[str]) -> np.ndarray:
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        q_tf = Counter(query_tokens)
        for term, count in q_tf.items():
            col = self._vocab.get(term)
            if col is not None:
                q_vec[col] = (1.0 + math.log(count)) * self._tfidf_idf[term]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return np.zeros(len(self.chunks), dtype=np.float64)
        q_vec /= q_norm
        return (self._tfidf_matrix @ q_vec).astype(np.float64)


def _max_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    max_v = float(arr.max())
    if max_v <= 0.0:
        return np.zeros_like(arr)
    return arr / max_v
