"""DEPRECATED — vector_store.py has been split into the src/retrieval/ layer.

This shim re-exports the old public symbols so any existing code that still
imports from this path continues to work. Update imports to the new locations:

    index_hotels         → from src.retrieval.indexes.hotel_index import index_hotels
    search_hotel_by_name → from src.retrieval.retrievers.hotel_retriever import search_hotel_by_name
"""

import warnings

warnings.warn(
    "src.bot.tools.vector_store is deprecated. "
    "Import from src.retrieval.indexes.hotel_index or "
    "src.retrieval.retrievers.hotel_retriever instead.",
    DeprecationWarning,
    stacklevel=2,
)

from src.retrieval.indexes.hotel_index import index_hotels  # noqa: F401, E402
from src.retrieval.retrievers.hotel_retriever import search_hotel_by_name  # noqa: F401, E402

__all__ = ["index_hotels", "search_hotel_by_name"]
