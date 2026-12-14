# Project 5: Classical Philosophy & Statecraft Text Explorer

A strictly grounded Retrieval-Augmented Generation (RAG) system built over the 50-page corpus `arthashastra_and_gita_compendium_50p.pdf` using **PyPDF**, **ChromaDB** (persisted locally), and **Google Gemini** (`gemini-embedding-001` + `gemini-3.5-flash-lite`) with an offline SentenceTransformer + extractive QA fallback.

---

## RAG Architecture & Workflow

```
arthashastra_and_gita_compendium_50p.pdf (50 pages)
        │
        ▼
[1. PDF Ingestion]           pypdf.PdfReader extracts 1-indexed page text
        │
        ▼
[2. Overlapping Chunking]    Recursive boundary splitter (CHUNK_SIZE=950, CHUNK_OVERLAP=220)
        │                    assigns chunk_id (p<page>_c<idx>) & page metadata
        ▼
[3. Embedding Generation]    Gemini `gemini-embedding-001` (RETRIEVAL_DOCUMENT)
        │                    or local `all-MiniLM-L6-v2` when GEMINI_API_KEY is unset
        ▼
[4. ChromaDB Persistence]    chromadb.PersistentClient('./chroma_db', cosine space)
        │                    reloads persisted vectors without re-embedding
        ▼
[5. Retrieval + Grounding]   Query embedding -> Top-K (k=4) chunks -> Strict JSON-schema
                             Gemini generation (temp=0.0) constrained to context only;
                             returns {"answer": "[not found]", "sources": []} if absent.
```

---

## Core Implementation Details

### 1. PDF Ingestion (`ingest.py`)
- `load_pdf_pages()` reads `data/arthashastra_and_gita_compendium_50p.pdf` with `pypdf.PdfReader`, normalizes line breaks and whitespace, and retains 1-indexed page numbers (`1`–`50`) for accurate citation tracking.

### 2. Text Chunking (`ingest.py`)
- `chunk_pages()` divides each page using `_split_text_with_overlap()` with `CHUNK_SIZE=950` characters and `CHUNK_OVERLAP=220` characters, preferring paragraph (`\n\n`), line (`\n`), sentence (`. `), and word boundaries.
- Each chunk is tagged with `chunk_id` (e.g., `p8_c0`), `page` number, `chunk_index`, and `source` filename, producing **107 chunks** across the 50-page PDF.

### 3. Embedding Generation (`embeddings.py`)
- Controlled via `.env` (`GEMINI_API_KEY`):
  - **Primary (Gemini API)**: `GeminiEmbeddingBackend` calls `gemini-embedding-001` with `task_type="RETRIEVAL_DOCUMENT"` for corpus chunks and `task_type="RETRIEVAL_QUERY"` for user queries, with automatic retry/backoff for free-tier rate limits.
  - **Local Fallback**: `LocalEmbeddingBackend` uses `sentence-transformers` (`all-MiniLM-L6-v2`) with normalized embeddings when no API key is present.

### 4. ChromaDB Persistence (`ingest.py`)
- `ensure_vector_store()` opens `chromadb.PersistentClient(path="./chroma_db")` using cosine distance (`hnsw:space: cosine`).
- Collections are scoped by embedding backend (`statecraft_compendium_gemini` vs `statecraft_compendium_local`) to avoid vector dimension mismatches.
- On subsequent runs, if `collection.count() > 0`, ChromaDB reloads directly from disk **without re-generating embeddings**.

### 5. Required Function & Strict Grounding (`rag.py`)
```python
def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
```
- `answer()` retrieves the top-`k` (`TOP_K=4`) chunks and instructs `gemini-3.5-flash-lite` (`temperature=0.0`, structured JSON schema `_GroundedLLMOutput`) to answer **only** from the retrieved context passages.
- If the answer is unavailable in the PDF, it returns **exact** `{"answer": "[not found]", "sources": []}`.

---

## Project Structure

```
.
├── .env.example             # Environment variable template (no hardcoded secrets)
├── .gitignore
├── requirements.txt
├── config.py                # Loads .env settings
├── embeddings.py            # Gemini & local embedding backends
├── ingest.py                # PDF ingestion, overlapping chunking, ChromaDB persistence
├── rag.py                   # Retrieval, strict grounding, and answer(question) API
├── main.py                  # CLI runner for Q1–Q5 and custom queries
├── data/
│   └── arthashastra_and_gita_compendium_50p.pdf
├── chroma_db/               # Persisted ChromaDB vector store (107 chunks)
├── assets/
│   └── execution_output.png # Screenshot of execution output
└── tests/
    └── test_rag.py          # Automated ingestion, persistence, and Q1–Q5 tests
```

---

## Setup & Execution

```bash
# 1. Create and activate virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (never hardcode API keys)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_key>

# 4. Run all five assessment questions
python main.py

# Optional: run a single question or run unit tests
python main.py --question "What are the seven limbs of state?"
python -m unittest discover -s tests -v
```

---

## Assessment Questions & Generated Outputs

### Q1
**Question:** According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?  
**Generated Answer:** According to the Saptanga theory, the seven interdependent organic limbs (Prakritis) of a sovereign state are: 1. Swamin (The Sovereign Ruler or King), 2. Amatya (The Council of Ministers and High Officials), 3. Janapada (The Territory and its Settled Population), 4. Durga (The Fortified Capital and Defensive Strongholds), 5. Kosha (The Royal Treasury and Financial Reserves), 6. Danda or Bala (The Standing Army and Coercive Authority), and 7. Mitra (The Steadfast Foreign Ally).  
**Sources:** `['Page 8 (p8_c0)']`

### Q2
**Question:** In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?  
**Generated Answer:** `[not found]`  
**Sources:** `[]`

### Q3
**Question:** How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?  
**Generated Answer:** In diplomatic missions, envoys (Dutas) are classified into exactly three distinct categories based on their level of authority: 1. Nisrishtarthah (A Plenipotentiary Ambassador), 2. Parimitarthah (An Envoy Extraordinary), and 3. Shasanaharah (A Royal Messenger or Bearer of Dispatches).  
**Sources:** `['Page 19 (p19_c0)']`

### Q4
**Question:** What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?  
**Generated Answer:** Chapter 2 compares the sage of steady wisdom (Sthitaprajna) who completely withdraws their senses from external sense objects to a tortoise (kurma) drawing its head and limbs entirely inside its protective shell.  
**Sources:** `['Page 36 (p36_c0)']`

### Q5
**Question:** Which political coalition won the 2024 Indian General Election?  
**Generated Answer:** `[not found]`  
**Sources:** `[]`

---

## Expected Answers vs. Actual Generated Answers

| ID | Expected Answer | Actual Generated Answer | Source Reference | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | Seven limbs (Prakritis): 1. Swamin (Sovereign Ruler/King), 2. Amatya (Council of Ministers/High Officials), 3. Janapada (Territory & Settled Population), 4. Durga (Fortified Capital/Defensive Strongholds), 5. Kosha (Royal Treasury/Financial Reserves), 6. Danda or Bala (Standing Army/Coercive Authority), 7. Mitra (Steadfast Foreign Ally). | Lists all seven Prakritis accurately (`Swamin`, `Amatya`, `Janapada`, `Durga`, `Kosha`, `Danda or Bala`, `Mitra`) with descriptions grounded in Book VI, Chapter 1. | `Page 8 (p8_c0)` | Match |
| **Q2** | `[not found]` (Battle of Plassey is absent from the PDF; external knowledge must not be used). | `[not found]` | `[]` | Exact Match |
| **Q3** | Three categories: 1. Nisrishtarthah (Plenipotentiary Ambassador), 2. Parimitarthah (Envoy Extraordinary), 3. Shasanaharah (Royal Messenger / Bearer of Dispatches). | States exactly three distinct categories and lists `Nisrishtarthah`, `Parimitarthah`, and `Shasanaharah` with their designations from Book I, Chapter 16. | `Page 19 (p19_c0)` | Match |
| **Q4** | A tortoise (*kurma*) drawing its head and limbs entirely inside its protective shell (Part II, Chapter 2, Verse 58). | Compares the sage of steady wisdom (*Sthitaprajna*) withdrawing senses to a tortoise (*kurma*) drawing its head and limbs entirely inside its protective shell. | `Page 36 (p36_c0)` | Match |
| **Q5** | `[not found]` (2024 Indian General Election is absent from the PDF; external knowledge must not be used). | `[not found]` | `[]` | Exact Match |

---

## Execution Output Screenshot

![Execution Output](assets/execution_output.png)
