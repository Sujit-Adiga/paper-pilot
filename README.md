# AI Research Assistant — Knowledge Base Builder (Milestone 1)

This is the first milestone of a production-quality **RAG (Retrieval-Augmented
Generation) research assistant**. This milestone builds only the **PDF
ingestion and knowledge base pipeline** — no chatbot, retrieval, or question
answering yet. That comes in a later milestone.

## What this does

1. Lets a user upload multiple PDF files via a Streamlit UI.
2. Extracts text from every page of every PDF (PyMuPDF).
3. Splits the text into overlapping chunks (LangChain `RecursiveCharacterTextSplitter`).
4. Generates embeddings for every chunk (Google Generative AI Embeddings).
5. Builds a FAISS vector index from the embedded chunks.
6. Saves the FAISS index locally to `vector_db/`.
7. Shows live progress and status messages in the UI.

## Project structure

```
project/
├── app.py                     # Streamlit UI + pipeline orchestration only
├── ingestion/
│   ├── __init__.py
│   ├── pdf_loader.py          # PDF -> raw text per page (PyMuPDF)
│   ├── chunker.py             # Page text -> overlapping chunks (LangChain)
│   ├── embeddings.py          # Google Generative AI embeddings client
│   └── vector_store.py        # Chunks + embeddings -> FAISS index, save/load
├── vector_db/                 # FAISS index files are saved here (generated)
├── data/                      # Reserved for future use (e.g. cached uploads)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Architecture

The project follows a simple **layered / single-responsibility** design:

- **`app.py`** is the only file that touches Streamlit. It renders the UI and
  calls into the `ingestion` package step by step, updating a progress bar and
  status messages. It contains no PDF-parsing, chunking, embedding, or FAISS
  logic itself — that keeps the UI layer thin and the core logic reusable and
  unit-testable outside of Streamlit.
- **`ingestion/pdf_loader.py`** turns PDF bytes/paths into a list of
  `PageDocument` objects (one per page, tagged with file name and page
  number). It doesn't know about chunking or embeddings.
- **`ingestion/chunker.py`** turns `PageDocument` objects into `TextChunk`
  objects using LangChain's recursive character splitter, preserving source
  metadata (file name, page number, chunk index) on every chunk.
- **`ingestion/embeddings.py`** is solely responsible for constructing a
  configured `GoogleGenerativeAIEmbeddings` client, reading the API key from
  the environment (populated from `.env` via `python-dotenv`).
- **`ingestion/vector_store.py`** converts `TextChunk` objects into LangChain
  `Document` objects, builds a FAISS index from them using the embeddings
  client, and saves/loads that index to/from local disk.

Each module can be imported and tested independently of Streamlit, and each
has a single, clear responsibility — which keeps the codebase easy to extend
when the next milestone (retrieval + chat) is added on top.

## Setup

### 1. Clone / copy the project and create a virtual environment

```bash
python3.12 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your Gemini API key

Copy the example env file and add your key (get one at
https://aistudio.google.com/app/apikey):

```bash
cp .env.example .env
```

Edit `.env`:

```
GOOGLE_API_KEY=your_actual_api_key_here
```

**Never commit your real `.env` file** — it's already excluded via
`.gitignore`.

### 4. Run the app

```bash
streamlit run app.py
```

This opens the app in your browser (usually at `http://localhost:8501`).

### 5. Build a knowledge base

1. Upload one or more PDF files.
2. Click **"Build Knowledge Base"**.
3. Watch the progress bar move through: reading PDFs → chunking → creating
   embeddings → building FAISS index → done.
4. On success, the FAISS index is saved to the `vector_db/` folder
   (`index.faiss` + `index.pkl`).

## What's intentionally NOT included in this milestone

- No chatbot or conversational interface
- No retrieval / similarity search against the index
- No LLM prompt templates or question answering
- No conversation memory
- No AI agents

These will be built in the next milestone, on top of the `vector_db/` index
produced here.

## Notes on chunking configuration

Default chunk size and overlap live in `ingestion/chunker.py`:

```python
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
```

Adjust these constants if you want denser or coarser chunks — they're
centralized in one place rather than scattered through the codebase.

## Troubleshooting

- **"GOOGLE_API_KEY is not set" error**: Make sure `.env` exists (not just
  `.env.example`) and contains a valid key, and that you restarted
  `streamlit run app.py` after creating it.
- **"No readable pages were found"**: The PDF may be a scanned image with no
  embedded text layer (OCR is out of scope for this milestone).
- **FAISS install issues on Apple Silicon / certain platforms**: Ensure you're
  using `faiss-cpu` (not `faiss-gpu`) as pinned in `requirements.txt`.
