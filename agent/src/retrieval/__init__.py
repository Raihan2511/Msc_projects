"""Retrieval package — semantic search layer for hotel name resolution."""

from .retrievers.hotel_retriever import search_hotel_by_name
from .indexes.hotel_index import index_hotels

__all__ = ["search_hotel_by_name", "index_hotels"]
