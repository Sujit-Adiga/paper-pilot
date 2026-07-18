# PaperPilot - AI Research Assistant

## Project Vision

PaperPilot is a production-quality AI Research Assistant built using Retrieval-Augmented Generation (RAG).

The objective is NOT to create a simple "Chat with PDF" application.

The objective is to build a modular, scalable AI system that demonstrates strong software engineering and AI engineering practices suitable for a production environment and an excellent resume project.

---

# Tech Stack

Frontend
- Streamlit

Programming Language
- Python 3.12+

LLM
- Google Gemini

Embedding Providers
- Google Gemini Embeddings
- Sentence Transformers (local)

Vector Database
- FAISS

Framework
- LangChain

PDF Parsing
- PyMuPDF

---

# Current Architecture

User

↓

Streamlit UI

↓

RAG Pipeline

↓

Retriever

↓

Prompt Builder

↓

LLM Service

↓

Response Formatter

↓

Response

---

# Folder Structure

app.py
config.py

ingestion/
retrieval/
generation/
pipeline/
utils/
data/
vector_db/

---

# Design Principles

The project follows:

- SOLID Principles
- Separation of Concerns
- Single Responsibility Principle
- Modular Architecture
- Dependency Injection where appropriate
- Minimal coupling
- High cohesion

---

# Coding Rules

When implementing new features:

- Never rewrite working modules unnecessarily.
- Extend existing architecture.
- Prefer adding new modules over modifying old ones.
- Keep app.py as thin as possible.
- Avoid duplicated logic.
- Use dataclasses where appropriate.
- Use type hints everywhere.
- Write docstrings for public classes/functions.
- Use logging instead of print().
- Use configuration values from config.py.
- Do not hardcode API keys or model names.
- Keep functions small and reusable.

---

# Completed Milestones

✅ Milestone 1
Knowledge Base Creation

- PDF Upload
- Text Extraction
- Chunking
- Embeddings
- FAISS Storage

---

✅ Milestone 2
Semantic Retrieval

- Top-K Retrieval
- Metadata
- Similarity Scores

---

✅ Milestone 3
Grounded Answer Generation

- Prompt Builder
- Gemini Integration
- Response Formatter
- RAG Pipeline
- Source Citations

---

# Current Goal

Continue evolving PaperPilot into a professional AI Research Assistant.

Every new feature should improve one of:

- AI capability
- Software architecture
- User experience
- Production readiness

---

# Important Rules for AI Assistants

Before implementing anything:

1. Understand the existing architecture.
2. Preserve backward compatibility.
3. Modify the minimum number of files.
4. Explain architectural decisions.
5. Explain why each file changed.
6. Follow existing coding style.

Do NOT redesign the project unless explicitly requested.