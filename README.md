# AI Engineering Intern – Technical Assignment

**Drive-Safe Motor Insurance Conversational AI Chatbot**

A grounded conversational AI assistant that reads the **Drive-Safe Essential** and **Drive-Safe Comprehensive** motor insurance policy documents and answers customer questions accurately in plain, customer-friendly language—with multi-turn conversational memory, structured JSON outputs, and strict verbatim hallucination control.

---

## Live Deployment

- **Live App URL:** _Add your deployed URL here after completing the [Deployment Guide](#deployment-guide-backend--frontend) (e.g., `https://<your-app>.onrender.com` or `https://<your-app>.streamlit.app`)_
- **GitHub Repository:** `https://github.com/R-V-2003/AI-Engineering-Intern-Technical-Assignment`

---

## 1. Overall Architecture and Working

The project implements a modular **Retrieve → Contextualize → Generate → Verify** pipeline:

1. **Knowledge Consolidation & Section Chunking (`scripts/build_knowledge.py`, `src/pdf_loader.py`)**
   - Extracts text from `data/Drive-Safe-Comprehensive-Policy.pdf` and `data/Drive-Safe-Essential-Policy.pdf` using PyMuPDF (with `pypdf` fallback) into a unified [`knowledge.md`](knowledge.md).
   - Splits content into **15 section-aligned chunks**, preserving `policy_name`, `page_number`, and `section_heading` metadata for every passage.
2. **Conversational Memory & Query Rewriting (`src/memory.py`)**
   - `ConversationMemory` keeps the multi-turn history window (`MAX_HISTORY_TURNS=8`).
   - Elliptical follow-up questions (e.g., *"And what if it were a 2200cc car?"* after asking about `1600cc`) are contextualized into standalone search queries before retrieval.
3. **Hybrid Policy Retrieval (`src/retriever.py`)**
   - Ranks policy chunks using **BM25 (65%) + TF-IDF Cosine Similarity (35%)** with insurance domain query expansion (`cc`, `laptop`, `reduce premium`, `zero depreciation`) and plan-aware balancing.
4. **Structured LLM Generation (`src/llm_client.py`, `src/chatbot.py`)**
   - Supports **Groq**, **Google Gemini**, **OpenAI**, and **Ollama** via environment variables (no hardcoded credentials).
   - Enforces the exact structured JSON output format:
     ```json
     {
       "reply": "For a 1600 cc private car, the compulsory deductible is ₹2,000 per claim under both Drive-Safe Essential and Drive-Safe Comprehensive.",
       "source_quote": "| Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) |",
       "is_supported": true
     }
     ```
5. **Grounding & Hallucination Control (`src/grounding.py`)**
   - `verify_and_enforce_grounding()` checks every `is_supported: true` response to ensure `source_quote` exists verbatim inside the retrieved excerpts before sending it to the user.
6. **Interfaces (`web_app.py`, `app.py`, `cli.py`)**
   - **Flask Full-Stack Web App (`web_app.py`)**: Serves both the backend API (`/api/chat`, `/api/reset`) and an interactive chat UI with expandable **`View Policy Reference`** cards, structured JSON inspection, and one-click mandatory test prompts.
   - **Streamlit UI (`app.py`)**: Ready for Streamlit Community Cloud (`st.secrets` supported) with expandable **`View Policy Reference`** sections.
   - **CLI & Automated Test Runner (`cli.py`)**: Interactive terminal chat plus `--run-mandatory-tests` to run the 6-turn mandatory sequence and unsupported-question test.

---

## 2. How Document Retrieval Is Implemented

- Uses an in-memory hybrid **BM25 + L2-normalized TF-IDF cosine** retriever implemented with `numpy` (no heavy external vector database required).
- **Why hybrid lexical retrieval:** Policy terms rely on exact numeric thresholds (`below 1500cc`, `above 1500cc`, `₹2,000`, `₹2,500`, `Zero Depreciation`), where BM25 excels, while TF-IDF cosine + domain synonym expansion bridges natural customer phrasing (e.g., *"breaks the window and steals my laptop"* → `Personal Belongings`, `theft`, `laptops`).
- **Plan-aware ranking:** Queries naming `Essential` or `Comprehensive` apply a `1.25x` boost to that policy's chunks; general queries guarantee representation from both policies in the retrieved set.

---

## 3. How Conversational Memory Is Maintained

- `ConversationMemory` stores chronological `Customer` and `Assistant` turns.
- On every turn:
  1. `contextualize_query()` detects short or referential follow-ups (e.g., *"And what if it were a 2200cc car?"*, *"Can I add Zero Depreciation to the Essential plan instead?"*) and rewrites them into self-contained search queries (with a deterministic fallback if offline).
  2. The formatted conversation history is included in the LLM prompt so prior context (e.g., remembering the customer's `2200cc` car in Turn 4) carries forward cleanly.

---

## 4. How Hallucinations and Unsupported Answers Are Handled

Two independent guardrails prevent fabricated answers:

1. **Prompt & Schema Guardrail:** The system prompt prohibits external assumptions and instructs the model to set `is_supported: false` and `source_quote: ""` whenever the retrieved excerpts do not contain the answer.
2. **Programmatic Verbatim Verification (`find_verbatim_match`):**
   - If `is_supported` is `false`, `source_quote` is forced to `""`.
   - If `is_supported` is `true`, the verifier matches `source_quote` against the retrieved chunks (exact match or whitespace/quote-normalized match snapping back to the exact source substring).
   - If a quote cannot be verified in the retrieved text, the answer is rejected (`verification_status = "rejected_ungrounded"`), `is_supported` is downgraded to `false`, `source_quote` is cleared, and a safe "not available in the provided policy documents" reply is returned.

---

## 5. Failures Encountered During Development & How They Were Fixed

1. **Retriever Score Collapse on Plan-Specific Queries (`src/retriever.py`)**:
   - **Failure:** Min-max normalization `(score - min) / (max - min)` normalized the second-best relevant chunk to `0.0` on compact corpora, neutralizing the `1.25x` plan-preference multiplier (`0.0 * 1.25 = 0.0`) and dropping `Drive-Safe Essential` chunks on Turn 6.
   - **Fix:** Switched to max normalization (`score / max_score`), preserving positive non-zero scores across all matching chunks before applying plan boosts.
2. **Live API Rate Limiting on Multi-Turn Runs (`src/llm_client.py`)**:
   - **Failure:** Rapid sequential turns in `--run-mandatory-tests` hit Groq's 8,000 TPM limit (`HTTP 429`) on Turn 4.
   - **Fix:** Added automatic `Retry-After` / backoff retry handling (`_extract_retry_seconds`) in `OpenAICompatibleClient._post_chat` and tuned `TOP_K_CHUNKS=4`.

---

## Local Setup & Running

### 1. Clone & Install
```bash
git clone https://github.com/R-V-2003/AI-Engineering-Intern-Technical-Assignment.git
cd AI-Engineering-Intern-Technical-Assignment
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your API key (never commit `.env`):
```bash
cp .env.example .env   # On Windows PowerShell: copy .env.example .env
```
Example `.env` for Groq:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
KNOWLEDGE_FILE=knowledge.md
TOP_K_CHUNKS=4
```
*(You can also set `LLM_PROVIDER=gemini`, `openai`, or `ollama` in `.env`.)*

### 3. Run Unit Tests (Offline)
```bash
python -m unittest discover -s tests -v
```

### 4. Run Mandatory 6-Turn Conversation + Unsupported Question Test
```bash
python cli.py --run-mandatory-tests
```
Results are saved to [`logs/mandatory_test_results.md`](logs/mandatory_test_results.md) and [`logs/mandatory_test_results.json`](logs/mandatory_test_results.json).

### 5. Run the UI Locally
- **Web App (Flask — backend + frontend together):**
  ```bash
  python web_app.py
  ```
  Open `http://127.0.0.1:5000`.
- **Streamlit App:**
  ```bash
  streamlit run app.py
  ```
- **Terminal CLI:**
  ```bash
  python cli.py
  ```

---

## Deployment Guide (Backend + Frontend)

> **Architecture Note:** This app does **not** require a separate frontend server and backend server. Both `web_app.py` (Flask) and `app.py` (Streamlit) bundle the Python RAG backend and web UI into a single deployable service. Choose **either** Option A or Option B below:

### Option A — Deploy on Render (Flask Full-Stack: `web_app.py`) — Recommended
1. Go to [Render](https://render.com) → **New +** → **Web Service**.
2. Connect your GitHub repository `R-V-2003/AI-Engineering-Intern-Technical-Assignment`.
3. Configure the service:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn web_app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120` *(already defined in [`Procfile`](Procfile))*
4. Add **Environment Variables** in Render Dashboard:
   - `LLM_PROVIDER` = `groq` *(or `gemini` / `openai`)*
   - `GROQ_API_KEY` = `<your_api_key>`
   - `GROQ_MODEL` = `openai/gpt-oss-120b`
   - `KNOWLEDGE_FILE` = `knowledge.md`
   - `TOP_K_CHUNKS` = `4`
   - `FLASK_SECRET_KEY` = `<any random secret string>`
5. Click **Deploy Web Service**. Once live, copy your `https://...onrender.com` URL into the **Live Deployment** section at the top of this README.

### Option B — Deploy on Streamlit Community Cloud (`app.py`)
1. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
2. Select repository `R-V-2003/AI-Engineering-Intern-Technical-Assignment`, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "your_groq_api_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   KNOWLEDGE_FILE = "knowledge.md"
   TOP_K_CHUNKS = "4"
   ```
4. Click **Deploy** and copy the resulting `https://...streamlit.app` URL into the **Live Deployment** section above.

---

## Project Structure

```text
├── app.py                              # Streamlit UI (with st.secrets + View Policy Reference)
├── web_app.py                          # Flask backend + HTML/CSS/JS frontend UI
├── cli.py                              # Interactive CLI & --run-mandatory-tests runner
├── knowledge.md                        # Consolidated knowledge base from both policy PDFs
├── Procfile                            # Gunicorn start command for Render / Railway
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── data/
│   ├── Drive-Safe-Comprehensive-Policy.pdf
│   └── Drive-Safe-Essential-Policy.pdf
├── logs/
│   ├── mandatory_test_results.md       # Saved 6-turn + unsupported test conversation log
│   └── mandatory_test_results.json
├── scripts/
│   └── build_knowledge.py              # Extracts PDFs into knowledge.md
├── src/
│   ├── chatbot.py                      # Main orchestrator
│   ├── config.py                       # Environment configuration
│   ├── grounding.py                    # Pydantic schema & verbatim verification
│   ├── llm_client.py                   # Groq / Gemini / OpenAI / Ollama clients + retry logic
│   ├── memory.py                       # Multi-turn history & query contextualization
│   ├── pdf_loader.py                   # PDF & knowledge.md loader + section chunking
│   └── retriever.py                    # Hybrid BM25 + TF-IDF cosine retriever
└── tests/
    └── test_pipeline.py                # Offline unit & web endpoint tests
```
