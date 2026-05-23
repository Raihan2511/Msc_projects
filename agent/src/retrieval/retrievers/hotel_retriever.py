"""Hotel retriever — semantic search for hotels by name/description/city using FAISS.

Responsible for:
  - Generating embedding for the query string
  - Querying FAISS for cosine similarity
  - Filtering by SIMILARITY_THRESHOLD and mapping back to metadata
"""

from loguru import logger
import numpy as np

import faiss
from loguru import logger
import numpy as np

from src.retrieval.vectorstores.local_store import get_local_index
from src.bot.tools.base import openai_client, secrets

# Minimum cosine similarity score to include a result (higher for OpenAI embeddings)
SIMILARITY_THRESHOLD: float = 0.75 


def search_hotel_by_name(query: str, limit: int = 3) -> list[dict]:
    """Semantic vector search for hotels matching the query via a local index."""
    if not query.strip():
        return []

    try:
        index, metadata = get_local_index()
        
        if index is None or index.ntotal == 0:
            logger.warning("[HotelRetriever] ⚠️ Local vector index is empty or not loaded.")
            return []

        if not openai_client:
            logger.error("[HotelRetriever] Azure OpenAI client not configured.")
            return []
            
        # Generate query embedding via Azure OpenAI
        response = openai_client.embeddings.create(
            model=secrets.get("AZURE_EMBEDDING_MODEL", "text-embedding-ada-002"),
            input=query
        )
        
        query_emb = np.array([response.data[0].embedding], dtype=np.float32)
        faiss.normalize_L2(query_emb)
        
        scores, indices = index.search(query_emb, limit)
        
        results = []
        for i in range(len(indices[0])):
            idx = int(indices[0][i])
            score = float(scores[0][i])
            
            if idx == -1 or idx >= len(metadata):
                continue
                
            if score < SIMILARITY_THRESHOLD:
                continue
                
            hotel_meta = metadata[idx]
            results.append({
                "hotel_id":  hotel_meta.get("hotel_id", ""),
                "name":      hotel_meta.get("name", ""),
                "city":      hotel_meta.get("city", ""),
                "brand":     hotel_meta.get("brand", ""),
                "certainty": round(score, 3), # Cosine similarity maps well to 'certainty'
            })

        logger.info(
            f"[HotelRetriever] '{query}' → {len(results)} result(s) "
            f"above threshold={SIMILARITY_THRESHOLD}"
        )
        return results

    except Exception as exc:
        logger.warning(f"[HotelRetriever] ⚠️ Search failed: {exc}")
        return []


__all__ = ["search_hotel_by_name", "SIMILARITY_THRESHOLD"]

