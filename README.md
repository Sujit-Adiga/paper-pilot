# PaperPilot

> A production-quality AI Research Assistant powered by Retrieval-Augmented Generation (RAG).

PaperPilot enables researchers, students, and engineers to interact with research papers using grounded AI. Users can upload multiple PDFs, build a semantic knowledge base, and receive citation-backed answers generated only from the uploaded documents.

Unlike a typical "Chat with PDF" application, PaperPilot is designed as a modular AI engineering project with a strong emphasis on clean architecture, extensibility, and production-quality software engineering.

---

## Features

### Current

- Upload multiple research papers
- Build a FAISS-based semantic knowledge base
- Pluggable embedding providers
  - Google Gemini
  - Sentence Transformers
- Semantic retrieval with similarity scoring
- Grounded answer generation
- Source citations
- Modular RAG pipeline
- Clean layered architecture

### Planned

- Multi-paper comparison
- Flashcard generation
- Interview question generation
- Quiz generation
- Research note generation
- Research workspace
- Export to Markdown/PDF
- Docker deployment

---

## Architecture

```
User
    │
    ▼
Streamlit UI
    │
    ▼
RAG Pipeline
    │
    ├───────────────┐
    ▼               ▼
Retriever      Prompt Builder
    │               │
    └──────► LLM Service
                    │
                    ▼
          Response Formatter
                    │
                    ▼
                 Response
```

A detailed architectural explanation is available in **ARCHITECTURE.md**.

---

## Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Frontend | Streamlit |
| Framework | LangChain |
| LLM | Google Gemini |
| Embeddings | Gemini / Sentence Transformers |
| Vector DB | FAISS |
| PDF Parser | PyMuPDF |

---

## Repository Structure

```text
PaperPilot/

├── app.py
├── config.py
├── ingestion/
├── retrieval/
├── generation/
├── pipeline/
├── utils/
├── vector_db/
├── README.md
├── ARCHITECTURE.md
├── PROJECT_CONTEXT.md
├── ROADMAP.md
└── CHANGELOG.md
```

---

## Getting Started

```bash
git clone <repo>

cd PaperPilot

pip install -r requirements.txt

streamlit run app.py
```

---

## Development Roadmap

See:

- ROADMAP.md
- CHANGELOG.md

---

## Documentation

- README.md
- ARCHITECTURE.md
- PROJECT_CONTEXT.md

---

## License

MIT