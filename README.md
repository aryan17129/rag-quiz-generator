# RAG MCQ Quiz Generator

An end-to-end **Retrieval-Augmented Generation (RAG)** multiple-choice quiz application built with **Streamlit**, **PyMuPDF**, **Sentence Transformers**, **ChromaDB**, and **Google Gemini (`gemini-3.5-flash-lite`)**. Upload any readable PDF document, index its text locally into a persistent vector database, retrieve the top 5 semantically relevant passages, and generate a validated 5-question multiple-choice quiz grounded strictly in your document.

---

## Key Features

- **Local PDF Ingestion & Validation**: Extracts text page-by-page using PyMuPDF while catching empty, non-PDF, corrupted, password-protected, scanned/image-only, and insufficient-text files.
- **Deterministic Chunking with Page Metadata**: Splits extracted text using LangChain's `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=150`) and preserves `document_id`, `document_name`, `page_number`, and `chunk_index`.
- **100% Local Embeddings & Persistent Vector Store**: Generates normalized embeddings locally via `SentenceTransformer("all-MiniLM-L6-v2")` and stores them in a persistent local ChromaDB collection (`data/chroma_db/`).
- **Genuine Top-5 Semantic RAG Pipeline**: Embeds an optional focus topic (or a default core-concept query), retrieves the top `5` matching chunks scoped to the active document, and passes only those chunks to Gemini.
- **Strict Structured Quiz Generation**: Produces exactly 5 distinct, easy-to-moderate MCQs (`A`–`D`), validates JSON schema, uniqueness, and retrieved `source_page` citations via Pydantic, retries up to 3 times on invalid output, and retries up to 3 times on temporary `429`/`503` Gemini API errors.
- **Server-Side Answer Isolation**: Strips `correct_answer` and `explanation` via `to_public_questions()` before rendering quiz radio widgets; answers are evaluated only after submission.
- **Interactive SaaS Quiz UI & Evaluation**: Dark navy/purple Streamlit interface featuring live processing status (`Uploading`, `Processing`, `Ready`), a 5-step sidebar workflow tracker, interactive radio selections, post-submission score/percentage breakdown, green/red option highlighting, source page references, duplicate-submission lock, and `Retake Quiz`.

---

## Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit (`streamlit`) | Interactive dark-themed dashboard, file uploader, session state, and results review |
| **PDF Parsing** | PyMuPDF (`pymupdf`) | Fast page-level text extraction and PDF integrity checks |
| **Text Splitting** | LangChain Text Splitters (`langchain-text-splitters`) | `RecursiveCharacterTextSplitter` (`800` chars / `150` overlap) |
| **Local Embeddings** | Sentence Transformers (`sentence-transformers`) | Local `all-MiniLM-L6-v2` normalized vector embeddings |
| **Vector Database** | ChromaDB (`chromadb`) | Local persistent `PersistentClient` with cosine similarity (`hnsw:space: cosine`) |
| **LLM** | Google Gemini (`google-genai`) | Grounded 5-MCQ JSON generation with `gemini-3.5-flash-lite` |
| **Validation** | Pydantic (`pydantic`) | Strict schema validation for chunks, options, questions, and evaluation results |
| **Configuration** | Python-dotenv (`python-dotenv`) | Environment variable loading from `.env` |

---

## Complete RAG Workflow

1. **PDF Upload & Text Extraction**
   - Users upload a PDF via `st.file_uploader` in `app.py`.
   - `extract_and_chunk_pdf()` in `services/pdf_processor.py` verifies PDF headers, checks for encryption/corruption/blank pages, and extracts cleaned text per page with 1-based page numbers.
2. **Text Chunking**
   - Each page's text is split with `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)` into `DocumentChunk` records carrying `chunk_id`, `document_id`, `document_name`, `page_number`, and `chunk_index`.
3. **Embedding Generation (Sentence Transformers)**
   - `EmbeddingService.embed_texts()` encodes all chunks locally using `all-MiniLM-L6-v2` with `normalize_embeddings=True` (no external embedding API calls).
4. **Vector Storage (ChromaDB)**
   - `VectorStoreService.upsert_document()` stores chunks, embeddings, and metadata in `chromadb.PersistentClient(path="data/chroma_db")`, replacing prior chunks for the same `document_id` to prevent duplicates.
5. **Semantic Retrieval (Top 5 Chunks)**
   - When **Generate Quiz** is clicked, `RetrievalService.retrieve_top_chunks()` embeds the optional focus topic (or `DEFAULT_RETRIEVAL_QUERY`) and queries ChromaDB with `where={"document_id": document_id}` and `top_k=5`.
6. **MCQ Generation (Google Gemini)**
   - `QuizGeneratorService.generate_quiz()` sends only the top 5 retrieved chunks to `gemini-3.5-flash-lite` via `genai.Client.models.generate_content()` with `response_mime_type="application/json"`.
   - Responses are validated against `GeneratedQuizPayload` and checked to confirm every `source_page` matches the retrieved chunks. Invalid outputs trigger up to `3` retries with validation feedback; temporary `429`/`503` API errors retry up to `3` times with exponential backoff.
   - If the retrieved chunks lack enough information for 5 distinct MCQs, `InsufficientContextError` is raised and displayed cleanly.
7. **Quiz Evaluation & Score Calculation**
   - After the user answers all 5 questions and clicks **Submit Quiz**, `evaluate_quiz()` compares selected options against the server-side `GeneratedQuizPayload` stored in `st.session_state`.
   - Calculates `correct_count`, `incorrect_count`, `score_out_of_5`, and `percentage`, locks repeated submission for that attempt, renders green/red option highlights with explanations and page citations, and enables **Retake Quiz**.

---

## Project Architecture

```mermaid
flowchart TD
    User["User (Browser / Streamlit UI)"] -->|Upload PDF| App["app.py (Streamlit Frontend & Session State)"]
    App -->|Raw PDF bytes| PDF["services/pdf_processor.py (PyMuPDF + Chunking 800/150)"]
    PDF -->|DocumentChunk list + metadata| Embed["services/embedding_service.py (SentenceTransformer all-MiniLM-L6-v2)"]
    Embed -->|Normalized 384-d vectors| VectorDB["services/vector_store.py (ChromaDB PersistentClient)"]
    VectorDB <-->|Persist & query| Storage[("data/chroma_db/")]

    User -->|Click Generate Quiz + Optional Topic| App
    App -->|Query string & document_id| Retrieve["services/retrieval_service.py"]
    Retrieve -->|Embed query| Embed
    Retrieve -->|Top-5 cosine similarity search| VectorDB
    VectorDB -->|Top 5 RetrievedChunks| QuizGen["services/quiz_generator.py"]
    QuizGen -->|Prompt with top-5 chunks only| Gemini["Google Gemini API (gemini-3.5-flash-lite)"]
    Gemini -->|Structured JSON + retries| QuizGen
    QuizGen -->|GeneratedQuizPayload kept server-side| App
    QuizGen -->|QuizQuestionPublic without answers| User

    User -->|Submit 5 Answers| App
    App -->|User selections + server-side answer key| Eval["services/evaluation_service.py"]
    Eval -->|QuizEvaluationResult| App
    App -->|Score, %, Green/Red Highlights & Explanations| User
```

---

## Project Structure & File Responsibilities

```text
rag-quiz-generator/
├── app.py                        # Streamlit UI, custom dark SaaS styling, workflow stepper, and session_state flow
├── config.py                     # Centralized constants (chunk 800/150, top-k 5, retries) and .env loaders
├── requirements.txt              # Python package dependencies
├── .env.example                  # Template environment variables (safe to commit)
├── .gitignore                    # Excludes .venv, .env, caches, and local ChromaDB files
├── README.md                     # Project documentation
├── models/
│   └── quiz_models.py            # Pydantic models for chunks, MCQs, validation rules, and evaluation output
├── services/
│   ├── pdf_processor.py          # PyMuPDF validation/extraction and LangChain 800/150 chunking
│   ├── embedding_service.py      # Local SentenceTransformer embedding generation (chunks & queries)
│   ├── vector_store.py           # Persistent ChromaDB client, upsertion, and filtered similarity search
│   ├── retrieval_service.py      # Orchestrates query embedding and top-5 chunk retrieval
│   ├── quiz_generator.py         # Gemini (gemini-3.5-flash-lite) MCQ generation, JSON/schema/429/503 retries
│   └── evaluation_service.py     # Server-side grading, score/percentage calculation, and per-question breakdown
└── data/
    └── chroma_db/                # Local persistent ChromaDB storage directory
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd rag-quiz-generator
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Gemini API Key Configuration

This application reads your Google Gemini API key from a local `.env` file using `python-dotenv` (`.env` is listed in `.gitignore` so secrets are never committed).

1. Copy `.env.example` to `.env`:

   **Windows (PowerShell):**
   ```powershell
   Copy-Item .env.example .env
   ```

   **macOS / Linux:**
   ```bash
   cp .env.example .env
   ```

2. Open `.env` and add your Gemini API key from Google AI Studio:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   ```

> **Security Note:** Never commit your `.env` file or hardcode API keys in source files.

---

## Running the Application

Start the Streamlit application from the project root:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

**macOS / Linux:**

```bash
streamlit run app.py
```

Then open the local URL printed in the terminal (typically `http://localhost:8501`) in your browser.

---

## Screenshots

> Add screenshots of your running application to a `docs/screenshots/` folder and update the image paths below when ready.

### 1. PDF Upload & Document Processing Status
<!-- ![PDF Upload and Processing Status](docs/screenshots/upload-and-status.png) -->
*Shows the dark purple SaaS header, sidebar 5-step workflow tracker, drag-and-drop PDF uploader, and green document processing banner.*

### 2. Generated 5-Question Quiz Interface
<!-- ![Generated Quiz Questions](docs/screenshots/quiz-questions.png) -->
*Displays the 5 individual MCQ cards with purple-highlighted radio selections and hidden server-side answer keys prior to submission.*

### 3. Quiz Evaluation & Results Panel
<!-- ![Quiz Evaluation Results](docs/screenshots/quiz-results.png) -->
*Displays the post-submission `Your Results` trophy card (score out of 5, percentage, correct/incorrect counts, performance label, and `Retake Quiz`) alongside green/red option highlights, explanations, and source page citations.*
