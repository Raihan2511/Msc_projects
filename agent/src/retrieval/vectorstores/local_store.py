"""FAISS vector store layer — memory-backed semantic index."""

import os
import pickle
import numpy as np
from loguru import logger
import faiss

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "local_db")
INDEX_FILE = os.path.join(DATA_DIR, "hotels_openai.index")
META_FILE = os.path.join(DATA_DIR, "hotels_openai_metadata.pkl")


# ---------------------------------------------------------------------------
# Singleton State
# ---------------------------------------------------------------------------

_index = None
_metadata = []


def get_local_index(dimension: int = 1536) -> tuple:
    """Lazy load the local vector index and metadata.
    
    Args:
        dimension: The dimension of the embeddings (default 1536 for OpenAI).
                   Only used if creating an empty index.
                   
    Returns:
        tuple: (vector_index, metadata_list)
    """
    global _index, _metadata
    
    if _index is None:
        if os.path.exists(INDEX_FILE) and os.path.exists(META_FILE):
            logger.info("Loading existing local vector index from disk...")
            _index = faiss.read_index(INDEX_FILE)
            with open(META_FILE, "rb") as f:
                _metadata = pickle.load(f)
            logger.info(f"Loaded {_index.ntotal} hotel vectors.")
        else:
            logger.info("No existing local index found. Creating empty index.")
            _index = faiss.IndexFlatIP(dimension)  # Inner Product (Cosine sim since vectors are normalized)
            _metadata = []
            
    return _index, _metadata


def save_local_index(index, metadata):
    """Save the index and metadata to disk."""
    global _index, _metadata
    _index = index
    _metadata = metadata
    
    os.makedirs(DATA_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_FILE)
    with open(META_FILE, "wb") as f:
        pickle.dump(metadata, f)
    logger.info(f"Saved vector index with {index.ntotal} vectors to {DATA_DIR}")


__all__ = [
    "get_local_index",
    "save_local_index",
]

