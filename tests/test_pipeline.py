"""Unit and pipeline tests using synthetic PDFs and a deterministic mock LLM."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.chatbot import PolicyChatbot
from src.grounding import PolicyResponse, verify_and_enforce_grounding
from src.memory import ConversationMemory
from src.pdf_loader import PolicyChunk, chunk_pages, load_policy_corpus
from src.retriever import PolicyRetriever


class MockLLMClient:
    """Deterministic mock LLM for verifying retrieval, memory, and grounding offline."""

    def __init__(self) -> None:
        self.rewrite_calls: list[str] = []
        self.answer_prompts: list[str] = []

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        self.rewrite_calls.append(user_prompt)
        latest = user_prompt.split("Latest customer message:", 1)[-1]
        if "Essential plan instead" in latest:
            return "Can I add Zero Depreciation to the Drive-Safe Essential plan?"
        if "2200cc" in latest:
            return "What is the compulsory deductible for a 2200cc car?"
        return "What is the voluntary deductible?"

    def generate_structured(self, system_prompt: str, user_prompt: str, schema, temperature: float = 0.0):
        self.answer_prompts.append(user_prompt)
        query_section = user_prompt.split("Resolved Standalone Query:", 1)[-1].split("Retrieved Policy Excerpts:", 1)[0]
        if "Zero Depreciation" in query_section:
            return PolicyResponse(
                reply="No, Zero Depreciation is available only on Drive-Safe Comprehensive, not Drive-Safe Essential.",
                source_quote="Zero Depreciation cover is not available under Drive-Safe Essential.",
                is_supported=True,
            )
        if "2200cc" in query_section:
            return PolicyResponse(
                reply="For a 2200cc car (exceeding 1500cc), the compulsory deductible is ₹2,000.",
                source_quote="Vehicles exceeding 1500cc: Compulsory Deductible is ₹2,000 per claim.",
                is_supported=True,
            )
        if "1600cc" in query_section:
            return PolicyResponse(
                reply="For a 1600cc car, the compulsory deductible is ₹2,000.",
                source_quote="Vehicles exceeding 1500cc: Compulsory Deductible is ₹2,000 per claim.",
                is_supported=True,
            )
        if "hallucinate_test" in user_prompt:
            return PolicyResponse(
                reply="Your deductible is ₹500.",
                source_quote="This quote does not exist anywhere in the policy documents.",
                is_supported=True,
            )
        return PolicyResponse(
            reply="I could not find that information in the provided policy documents.",
            source_quote="",
            is_supported=False,
        )


def _create_sample_pdf(path: Path, text: str) -> None:
    """Create a real PDF file using PyMuPDF (or reportlab) for PDF ingestion tests."""
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


class PolicyPipelineTests(unittest.TestCase):
    def test_pdf_extraction_chunking_and_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _create_sample_pdf(
                data_dir / "Drive-Safe Essential.pdf",
                (
                    "Drive-Safe Essential Motor Policy\n\n"
                    "Section 1: Deductibles\n"
                    "Vehicles up to 1500cc: Compulsory Deductible is ₹1,000 per claim.\n"
                    "Vehicles exceeding 1500cc: Compulsory Deductible is ₹2,000 per claim.\n\n"
                    "Section 2: Add-ons\n"
                    "Zero Depreciation cover is not available under Drive-Safe Essential.\n"
                ),
            )
            _create_sample_pdf(
                data_dir / "Drive-Safe Comprehensive.pdf",
                (
                    "Drive-Safe Comprehensive Motor Policy\n\n"
                    "Section 1: Deductibles\n"
                    "Vehicles exceeding 1500cc: Compulsory Deductible is ₹2,000 per claim.\n"
                    "Voluntary Deductible options reduce your annual own-damage premium.\n\n"
                    "Section 2: Exclusions\n"
                    "Personal belongings such as laptops, mobile phones, and luggage are excluded.\n"
                ),
            )

            chunks, policies = load_policy_corpus(data_dir)
            self.assertEqual(sorted(policies), ["Drive-Safe Comprehensive", "Drive-Safe Essential"])
            self.assertGreaterEqual(len(chunks), 2)

            retriever = PolicyRetriever(chunks)
            results = retriever.retrieve("laptop stolen after breaking window Comprehensive", top_k=3)
            self.assertTrue(any("laptops" in r.chunk.text.lower() for r in results))

    def test_conversational_memory_and_grounding_verification(self) -> None:
        chunks = [
            PolicyChunk(
                chunk_id="ess_1",
                policy_name="Drive-Safe Essential",
                source_file="Drive-Safe Essential.pdf",
                page_number=1,
                section_heading="Deductibles",
                text=(
                    "Vehicles exceeding 1500cc: Compulsory Deductible is ₹2,000 per claim. "
                    "Zero Depreciation cover is not available under Drive-Safe Essential."
                ),
            ),
            PolicyChunk(
                chunk_id="comp_1",
                policy_name="Drive-Safe Comprehensive",
                source_file="Drive-Safe Comprehensive.pdf",
                page_number=2,
                section_heading="Add-ons",
                text="Zero Depreciation add-on can be opted under Drive-Safe Comprehensive.",
            ),
        ]
        retriever = PolicyRetriever(chunks)
        llm = MockLLMClient()
        memory = ConversationMemory(max_history_turns=6)
        bot = PolicyChatbot(
            retriever=retriever,
            llm=llm,
            memory=memory,
            loaded_policies=["Drive-Safe Essential", "Drive-Safe Comprehensive"],
            top_k=2,
        )

        r1 = bot.ask("Hi, I have a 1600cc car. What will my compulsory deductible be?")
        self.assertTrue(r1.response.is_supported)
        self.assertIn("2,000", r1.response.source_quote)

        r2 = bot.ask("And what if it were a 2200cc car?")
        self.assertTrue(r2.response.is_supported)
        self.assertEqual(r2.standalone_query, "What is the compulsory deductible for a 2200cc car?")
        self.assertEqual(r2.verification_status, "verified_exact")

        r3 = bot.ask("Can I add Zero Depreciation to the Essential plan instead?")
        self.assertTrue(r3.response.is_supported)
        self.assertIn("not available", r3.response.source_quote)

    def test_grounding_rejects_fabricated_quote(self) -> None:
        chunks = [
            PolicyChunk(
                chunk_id="ess_1",
                policy_name="Drive-Safe Essential",
                source_file="Drive-Safe Essential.pdf",
                page_number=1,
                section_heading="Deductibles",
                text="Vehicles exceeding 1500cc: Compulsory Deductible is ₹2,000 per claim.",
            )
        ]
        retriever = PolicyRetriever(chunks)
        retrieved = retriever.retrieve("deductible", top_k=1)

        hallucinated = PolicyResponse(
            reply="Your deductible is ₹500.",
            source_quote="Vehicles exceeding 1500cc: Compulsory Deductible is ₹500 per claim.",
            is_supported=True,
        )
        verified = verify_and_enforce_grounding(hallucinated, retrieved, "deductible")
        self.assertFalse(verified.response.is_supported)
        self.assertEqual(verified.response.source_quote, "")
        self.assertEqual(verified.verification_status, "rejected_ungrounded")

    def test_normalized_quote_snaps_to_verbatim(self) -> None:
        chunks = [
            PolicyChunk(
                chunk_id="comp_1",
                policy_name="Drive-Safe Comprehensive",
                source_file="Drive-Safe Comprehensive.pdf",
                page_number=3,
                section_heading="Exclusions",
                text="Personal belongings\nsuch as laptops, phones, and cash are not covered.",
            )
        ]
        retriever = PolicyRetriever(chunks)
        retrieved = retriever.retrieve("laptops covered", top_k=1)

        candidate = PolicyResponse(
            reply="Laptops are not covered.",
            source_quote="Personal belongings such as laptops, phones, and cash are not covered.",
            is_supported=True,
        )
        verified = verify_and_enforce_grounding(candidate, retrieved, "laptops covered")
        self.assertTrue(verified.response.is_supported)
        self.assertEqual(verified.verification_status, "verified_normalized")
        self.assertIn("Personal belongings\nsuch as laptops", verified.response.source_quote)

    def test_chunk_pages_preserves_metadata(self) -> None:
        pages = [(1, "Section 1: Coverage\n\nThis policy covers third-party liability.")]
        chunks = chunk_pages(pages, policy_name="Drive-Safe Essential", source_file="essential.pdf")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[0].policy_name, "Drive-Safe Essential")

    def test_flask_web_ui_endpoints(self) -> None:
        import web_app

        class WebMockLLM(MockLLMClient):
            def generate_structured(self, system_prompt: str, user_prompt: str, schema, temperature: float = 0.0):
                return PolicyResponse(
                    reply="For a 1600cc car, the compulsory deductible is ₹2,000.",
                    source_quote="| Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) |",
                    is_supported=True,
                )

        original_llm = web_app._LLM
        web_app._LLM = WebMockLLM()
        try:
            client = web_app.app.test_client()
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn(b"View Policy Reference", home.data)

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.get_json()["status"], "ok")

            chat = client.post("/api/chat", json={"message": "Hi, I have a 1600cc car. What will my compulsory deductible be?"})
            self.assertEqual(chat.status_code, 200)
            payload = chat.get_json()
            self.assertTrue(payload["structured_response"]["is_supported"])
            self.assertIn("2,000", payload["structured_response"]["source_quote"])

            reset = client.post("/api/reset")
            self.assertEqual(reset.status_code, 200)
        finally:
            web_app._LLM = original_llm


if __name__ == "__main__":
    unittest.main()
