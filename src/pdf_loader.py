"""PDF text extraction and section-aware chunking for Drive-Safe policy documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PolicyChunk:
    """A single indexed passage extracted from a policy PDF."""

    chunk_id: str
    policy_name: str
    source_file: str
    page_number: int
    section_heading: str
    text: str


def infer_policy_name(file_path: Path, first_page_text: str = "") -> str:
    """Infer a canonical policy name from the filename or opening text."""
    combined = f"{file_path.stem} {first_page_text[:400]}".lower()
    if "essential" in combined:
        return "Drive-Safe Essential"
    if "comprehensive" in combined:
        return "Drive-Safe Comprehensive"
    # Fallback to cleaned stem
    return re.sub(r"[_-]+", " ", file_path.stem).strip()


def extract_pages_from_pdf(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, text) tuples using PyMuPDF with pypdf fallback."""
    pages: list[tuple[int, str]] = []
    try:
        import fitz  # PyMuPDF

        with fitz.open(pdf_path) as doc:
            for idx, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                cleaned = _normalize_page_text(text)
                if cleaned:
                    pages.append((idx, cleaned))
        if pages:
            return pages
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = _normalize_page_text(text)
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def _normalize_page_text(text: str) -> str:
    """Clean excessive whitespace while preserving line breaks and verbatim punctuation."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Collapse 3+ consecutive blank lines into 2
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _looks_like_heading(line: str) -> bool:
    """Heuristic to detect section headings for metadata tagging."""
    stripped = line.strip()
    if not stripped or len(stripped) > 85:
        return False
    if re.match(r"^(\d+(\.\d+)*|[A-Z]\.|Section\s+\d+)", stripped):
        return True
    if stripped.endswith(":") and len(stripped.split()) <= 8:
        return True
    if stripped.isupper() and len(stripped.split()) <= 10:
        return True
    return False


def _split_by_sections(page_text: str) -> list[tuple[str, str]]:
    """Split page text into (section_heading, body) pairs so each section stays intact."""
    sections: list[tuple[str, str]] = []
    current_heading = "General Policy Terms"
    current_lines: list[str] = []

    for line in page_text.splitlines():
        stripped = line.strip()
        if re.match(r"^SECTION\s+\d+\s*:", stripped, flags=re.IGNORECASE):
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_heading, body))
                current_lines = []
            current_heading = stripped
        current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    return sections or [(current_heading, page_text)]


def chunk_pages(
    pages: list[tuple[int, str]],
    policy_name: str,
    source_file: str,
    max_chars: int = 950,
    overlap_chars: int = 150,
) -> list[PolicyChunk]:
    """Split extracted PDF pages into section-aligned, overlapping chunks."""
    chunks: list[PolicyChunk] = []
    chunk_counter = 0

    for page_num, page_text in pages:
        for section_heading, section_body in _split_by_sections(page_text):
            if len(section_body) <= max_chars:
                chunk_counter += 1
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{policy_name.lower().replace(' ', '_')}_p{page_num}_c{chunk_counter}",
                        policy_name=policy_name,
                        source_file=source_file,
                        page_number=page_num,
                        section_heading=section_heading,
                        text=section_body,
                    )
                )
                continue

            blocks = _split_long_block(section_body, max_chars=max_chars)
            buffer = ""
            for block in blocks:
                candidate = f"{buffer}\n{block}".strip() if buffer else block
                if len(candidate) <= max_chars:
                    buffer = candidate
                else:
                    if buffer:
                        chunk_counter += 1
                        chunks.append(
                            PolicyChunk(
                                chunk_id=f"{policy_name.lower().replace(' ', '_')}_p{page_num}_c{chunk_counter}",
                                policy_name=policy_name,
                                source_file=source_file,
                                page_number=page_num,
                                section_heading=section_heading,
                                text=buffer,
                            )
                        )
                        overlap = buffer[-overlap_chars:].strip() if overlap_chars > 0 else ""
                        if overlap and " " in overlap:
                            overlap = overlap.split(" ", 1)[1]
                        buffer = f"{overlap}\n{block}".strip() if overlap else block
                    else:
                        buffer = block

            if buffer:
                chunk_counter += 1
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{policy_name.lower().replace(' ', '_')}_p{page_num}_c{chunk_counter}",
                        policy_name=policy_name,
                        source_file=source_file,
                        page_number=page_num,
                        section_heading=section_heading,
                        text=buffer,
                    )
                )

    return chunks


def _split_long_block(block: str, max_chars: int) -> list[str]:
    """Split an oversized text block along line boundaries."""
    lines = block.splitlines()
    pieces: list[str] = []
    acc = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        candidate = f"{acc}\n{line}".strip() if acc else line
        if len(candidate) <= max_chars:
            acc = candidate
        else:
            if acc:
                pieces.append(acc)
            acc = line
    if acc:
        pieces.append(acc)
    return pieces


def load_knowledge_file(knowledge_path: Path) -> tuple[list[PolicyChunk], list[str]]:
    """Load and chunk a consolidated knowledge.md file organized by Policy and Page headers."""
    raw = knowledge_path.read_text(encoding="utf-8")
    policy_blocks = re.split(r"^##\s+Policy:\s*", raw, flags=re.MULTILINE)

    all_chunks: list[PolicyChunk] = []
    policy_names: list[str] = []

    for block in policy_blocks[1:]:
        header_line, _, rest = block.partition("\n")
        source_match = re.search(r"\(Source:\s*([^)]+)\)", header_line)
        source_file = source_match.group(1).strip() if source_match else knowledge_path.name
        policy_name = re.sub(r"\s*\(Source:[^)]+\)\s*", "", header_line).strip()

        page_parts = re.split(r"^###\s+Page\s+(\d+)\s*$", rest, flags=re.MULTILINE)
        pages: list[tuple[int, str]] = []
        if len(page_parts) >= 3:
            for i in range(1, len(page_parts), 2):
                p_num = int(page_parts[i])
                p_text = page_parts[i + 1].strip()
                if p_text:
                    pages.append((p_num, p_text))
        elif rest.strip():
            pages.append((1, rest.strip()))

        if pages:
            policy_names.append(policy_name)
            all_chunks.extend(
                chunk_pages(
                    pages=pages,
                    policy_name=policy_name,
                    source_file=source_file,
                )
            )

    if not all_chunks:
        raise ValueError(f"Knowledge file '{knowledge_path}' contained no parseable policy sections.")

    return all_chunks, policy_names


def load_policy_corpus(
    data_dir: Path,
    knowledge_file: Path | None = None,
) -> tuple[list[PolicyChunk], list[str]]:
    """Load chunks from consolidated knowledge_file if present, else from PDFs in data_dir."""
    if knowledge_file is not None and knowledge_file.exists():
        return load_knowledge_file(knowledge_file)

    if not data_dir.exists():
        raise FileNotFoundError(f"Policy data directory does not exist: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No policy PDF files found in '{data_dir}'. "
            "Please place Drive-Safe Essential and Drive-Safe Comprehensive PDFs there."
        )

    all_chunks: list[PolicyChunk] = []
    policy_names: list[str] = []

    for pdf_file in pdf_files:
        pages = extract_pages_from_pdf(pdf_file)
        if not pages:
            continue
        policy_name = infer_policy_name(pdf_file, pages[0][1])
        policy_names.append(policy_name)
        all_chunks.extend(
            chunk_pages(
                pages=pages,
                policy_name=policy_name,
                source_file=pdf_file.name,
            )
        )

    if not all_chunks:
        raise ValueError(f"PDF files were found in '{data_dir}', but no extractable text was produced.")

    return all_chunks, policy_names
