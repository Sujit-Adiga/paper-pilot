"""
Pipeline package.

Contains the orchestration layer that wires the `retrieval` and
`generation` packages together into a single, callable workflow:

    rag_pipeline -> answer_question(question) -> GeneratedResponse

`app.py` (and any future feature: multi-turn chat, agents, etc.)
should call into this package rather than calling `retrieval` or
`generation` modules directly, so that the orchestration logic lives
in exactly one place.
"""
