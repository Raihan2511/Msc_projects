"""Hotel index — populates FAISS with hotel embeddings from sanity_data.json.

Responsible for:
  - Taking processed hotel dicts (from taj_data_loader)
  - Generating sentence embeddings for hotel names and descriptions
  - Indexing these vectors into FAISS and storing metadata
  - Skipping re-indexing if data already exists on disk
"""

from loguru import logger
import numpy as np

import faiss
from loguru import logger
import numpy as np

from src.retrieval.vectorstores.local_store import (
    get_local_index,
    save_local_index,
)
from src.bot.tools.base import openai_client, secrets


def index_hotels(hotels: list[dict]) -> bool:
    """Populate the local vector index from processed hotel dicts."""
    if not hotels:
        logger.warning("[HotelIndex] Called with empty hotel list — skipping")
        return False

    if not openai_client:
        logger.error("[HotelIndex] Azure OpenAI client not configured. Cannot generate embeddings.")
        return False

    try:
        index, metadata = get_local_index()

        # Skip if already fully indexed
        if index.ntotal >= len(hotels):
            logger.info(f"[HotelIndex] Already indexed {index.ntotal} hotels — skipping re-index")
            return True

        logger.info(f"[HotelIndex] Extracting texts for {len(hotels)} hotels...")
        
        # Combine fields for embedding: name + city + description
        texts_to_embed = [
            f"{h.get('name', '')}. {h.get('city', '')}. {h.get('description', '')}"
            for h in hotels
        ]

        logger.info("[HotelIndex] Generating embeddings (Azure OpenAI)...")
        response = openai_client.embeddings.create(
            model=secrets.get("AZURE_EMBEDDING_MODEL", "text-embedding-ada-002"),
            input=texts_to_embed
        )
        
        # Extract embeddings and convert to float32 numpy array
        embeddings_list = [item.embedding for item in response.data]
        embeddings = np.array(embeddings_list, dtype=np.float32)
        
        # Normalize for inner product (cosine similarity)
        faiss.normalize_L2(embeddings)
        
        logger.info("[HotelIndex] Adding to local index...")
        
        dimension = embeddings.shape[1]
        
        # Re-create index if dimensions don't match or we're replacing
        if index.d != dimension:
            logger.info(f"[HotelIndex] Adjusting local index dimension to {dimension}.")
            index = faiss.IndexFlatIP(dimension)
            metadata.clear()
        elif index.ntotal > 0:
            index.reset()
            metadata.clear()
            
        index.add(embeddings)
        
        # Store essential metadata
        for h in hotels:
            metadata.append({
                "hotel_id":    h.get("hotel_id", ""),
                "name":        h.get("name", ""),
                "description": h.get("description", ""),
                "city":        h.get("city", ""),
                "brand":       h.get("brand", ""),
            })

        save_local_index(index, metadata)
        
        logger.info(f"[HotelIndex] ✅ Indexed {len(hotels)} hotels successfully")
        return True

    except Exception as exc:
        logger.warning(f"[HotelIndex] ⚠️ Failed to index hotels: {exc}")
        return False


__all__ = ["index_hotels"]
