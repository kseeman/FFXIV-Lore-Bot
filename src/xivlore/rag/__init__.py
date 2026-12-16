"""Retrieval-augmented answering over the built corpus with a local Ollama model."""

SEARCH_MODES = ("vector", "keyword", "hybrid")
# Hybrid scored 38/51 on the eval against 35/51 for vector and 33/51 for keyword:
# keywords catch exact names (Moggle Mog, Endsinger) that vector search misses.
DEFAULT_SEARCH = "hybrid"
