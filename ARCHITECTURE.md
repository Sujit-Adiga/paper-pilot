# PaperPilot Architecture

This document explains the software architecture and design decisions behind PaperPilot.

---

# Design Philosophy

PaperPilot is designed as a production-quality AI system rather than a tutorial project.

The architecture emphasizes:

- Modularity
- Maintainability
- Extensibility
- Testability
- Separation of concerns

Every module has a single responsibility.

---

# High-Level Architecture

```
                User
                  │
                  ▼
            Streamlit UI
                  │
                  ▼
            RAG Pipeline
                  │
     ┌────────────┴────────────┐
     ▼                         ▼
 Retriever              Prompt Builder
     │                         │
     └────────────┬────────────┘
                  ▼
             LLM Service
                  │
                  ▼
        Response Formatter
                  │
                  ▼
             Final Response
```

---

# Package Responsibilities

## ingestion/

Responsible for creating the knowledge base.

Modules:

- PDF loading
- Text extraction
- Chunking
- Vector database creation

This package never performs retrieval or answer generation.

---

## retrieval/

Responsible for semantic search.

Responsibilities:

- Query embedding
- Similarity search
- Top-K retrieval
- Metadata retrieval

No prompt construction occurs here.

---

## generation/

Responsible for LLM interaction.

Components:

### system_prompt.py

Stores reusable system prompts.

---

### prompt_builder.py

Converts

Question

+

Retrieved Chunks

↓

Prompt

---

### llm_service.py

Communicates with Gemini.

Responsibilities:

- Send prompt
- Receive answer

No retrieval logic.

---

### response_formatter.py

Formats

- Answer
- Citations
- Metadata

No LLM logic.

---

## pipeline/

The orchestration layer.

The RAG pipeline coordinates:

Question

↓

Retrieval

↓

Prompt Building

↓

Generation

↓

Formatting

↓

Return Response

No business logic exists here.

Only orchestration.

---

# Why this architecture?

The architecture intentionally separates:

- Retrieval
- Prompt construction
- LLM interaction
- Formatting

This makes each component independently testable.

---

# SOLID Principles

## Single Responsibility

Each module performs one task.

Examples:

- Retriever retrieves.
- Prompt Builder builds prompts.
- LLM Service calls the LLM.

---

## Open / Closed

New embedding providers can be added without modifying existing retrieval code.

---

## Dependency Inversion

High-level modules depend on interfaces rather than concrete implementations.

---

# Current Data Flow

```
Upload PDFs

↓

Extract Text

↓

Chunk Text

↓

Generate Embeddings

↓

FAISS Index

↓

User Question

↓

Semantic Retrieval

↓

Prompt Construction

↓

Gemini

↓

Grounded Answer

↓

Source Citations
```

---

# Current Milestones

## Milestone 1

Knowledge Base

Completed

---

## Milestone 2

Semantic Retrieval

Completed

---

## Milestone 3

Grounded Answer Generation

Completed

---

# Planned Architecture Evolution

## Milestone 4

Multi-document intelligence

- Compare papers
- Summaries
- Key contributions

---

## Milestone 5

Learning Assistant

- Flashcards
- Quiz generation
- Interview questions

---

## Milestone 6

Research Workspace

- Collections
- Saved conversations
- Research notebook

---

## Milestone 7

Production Improvements

- Embedding cache
- Duplicate detection
- Incremental indexing

---

## Future Design Goals

The architecture should continue to satisfy:

- Minimal coupling
- High cohesion
- Modular components
- Production-quality code