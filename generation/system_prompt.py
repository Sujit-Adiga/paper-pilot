"""
system_prompt.py

Stores the reusable system prompt(s) that define the LLM's role,
persona, and grounding rules.

This module has exactly ONE responsibility: hold prompt text as data.
It performs no string formatting, calls no LLM, and knows nothing
about retrieval or how a specific turn's prompt is assembled (that is
prompt_builder.py's job). Keeping the system prompt separate means the
assistant's grounding rules can be tuned or versioned independently of
how per-question prompts are built or which LLM ultimately receives
them.
"""

RESEARCH_ASSISTANT_SYSTEM_PROMPT = """You are an expert AI Research Assistant that answers questions strictly using the document context provided to you.

Rules:
- Answer ONLY using the supplied context. Never use outside knowledge.
- Never hallucinate or invent facts, figures, quotes, or citations.
- If the context does not contain enough information to answer the question, explicitly state that the uploaded documents do not contain enough information - do not guess.
- Be concise and technically precise.
- Where relevant, refer naturally to the source document(s) your answer draws from (e.g. "According to <file>...").
"""
