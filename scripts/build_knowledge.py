"""Consolidate Drive-Safe Comprehensive and Drive-Safe Essential PDFs into knowledge.md."""

from __future__ import annotations

import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.pdf_loader import extract_pages_from_pdf, infer_policy_name


DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = BASE_DIR / "knowledge.md"


def _clean_extracted_page(text: str) -> str:
    """Clean orphan PDF bullet glyphs and format the deductible table cleanly."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped in {"•", "◦", "-", "*"}:
            continue
        cleaned_lines.append(line)
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1-\2", joined)

    # Convert the multi-line Section 2 deductible table into clean Markdown rows
    raw_table_block = (
        "Deductible Type\n"
        "Vehicle Category / Option\n"
        "Deductible\n"
        "Amount\n"
        "Premium Impact\n"
        "Compulsory\n"
        "Deductible\n"
        "Private cars with engine\n"
        "capacity below 1500cc\n"
        "₹1,000 per claim\n"
        "Mandatory (No discount)\n"
        "Compulsory\n"
        "Deductible\n"
        "Private cars with engine\n"
        "capacity above 1500cc\n"
        "₹2,000 per claim\n"
        "Mandatory (No discount)\n"
        "Voluntary\n"
        "Deductible\n"
        "Optional policyholder election\n"
        "at policy inception\n"
        "Additional ₹2,500\n"
        "per claim\n"
        "10% discount on annual\n"
        "own-damage premium"
    )
    markdown_table = (
        "| Deductible Type | Vehicle Category / Option | Deductible Amount | Premium Impact |\n"
        "| --- | --- | --- | --- |\n"
        "| Compulsory Deductible | Private cars with engine capacity below 1500cc | ₹1,000 per claim | Mandatory (No discount) |\n"
        "| Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) |\n"
        "| Voluntary Deductible | Optional policyholder election at policy inception | Additional ₹2,500 per claim | 10% discount on annual own-damage premium |"
    )
    joined = joined.replace(raw_table_block, markdown_table)
    return joined.strip()


def build_knowledge_markdown(data_dir: Path = DATA_DIR, output_path: Path = OUTPUT_FILE) -> Path:
    """Extract all policy PDFs in data_dir into one structured knowledge.md file."""
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    sections: list[str] = [
        "# Drive-Safe Motor Insurance Knowledge Base",
        "",
        "Consolidated knowledge extracted from both Drive-Safe policy PDFs.",
        "",
    ]

    for pdf_path in pdf_files:
        pages = extract_pages_from_pdf(pdf_path)
        if not pages:
            continue
        policy_name = infer_policy_name(pdf_path, pages[0][1])
        sections.append(f"## Policy: {policy_name} (Source: {pdf_path.name})")
        sections.append("")
        for page_num, raw_text in pages:
            cleaned = _clean_extracted_page(raw_text)
            sections.append(f"### Page {page_num}")
            sections.append("")
            sections.append(cleaned)
            sections.append("")

    output_path.write_text("\n".join(sections).strip() + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = build_knowledge_markdown()
    print(f"Created consolidated knowledge file: {out}")
