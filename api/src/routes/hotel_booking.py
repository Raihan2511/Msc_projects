"""Hotel booking API routes for hotel data and suggestions."""

import json
from fastapi import APIRouter, HTTPException, Query
from src.models.schemas import SuggestionModel
from src.services.session_store import RedisSessionStore

router = APIRouter()

REDIS_HOTELS_KEY = "hotel_concierge:hotels"
REDIS_ROOMS_KEY = "hotel_concierge:rooms"


def _get_redis() -> RedisSessionStore | None:
    """Return a Redis connection or None if unavailable."""
    import os
    redis_host = os.getenv("REDIS_HOST", "redis")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    for host in ([redis_host] if redis_host == "localhost" else [redis_host, "localhost"]):
        try:
            return RedisSessionStore(host=host, port=redis_port, db=0)
        except Exception:
            continue
    import logging
    logging.getLogger(__name__).error("Redis is unavailable — all connection attempts failed")
    return None

# ---------------------------------------------------------------------------
# Existing endpoints (unchanged)
# ---------------------------------------------------------------------------

@router.post("/suggestions")
async def get_suggestions(data: SuggestionModel):
    engine = _get_redis()
    if engine is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")
    result = engine.fetch(f"room:{data.room}")
    if result is None:
        raise HTTPException(status_code=404, detail="Room not found")
    return result


@router.get("/hotel-data")
async def get_hotel_data():
    """Retrieve cached hotel catalog data from Redis."""
    engine = _get_redis()
    if engine is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")
    hotels = engine.fetch(REDIS_HOTELS_KEY)
    rooms = engine.fetch(REDIS_ROOMS_KEY)
    if hotels is None:
        raise HTTPException(
            status_code=404,
            detail="Hotel data not cached yet. Trigger a search from the agent first.",
        )
    return {"hotels": hotels, "rooms": rooms, "count": len(hotels)}


@router.post("/refresh-hotel-data")
async def refresh_hotel_data():
    """Clear cached hotel data from Redis to force re-fetch on next agent search."""
    engine = _get_redis()
    if engine is None:
        raise HTTPException(status_code=503, detail="Redis unavailable")
    engine.delete(REDIS_HOTELS_KEY)
    engine.delete(REDIS_ROOMS_KEY)
    return {"status": "cleared", "message": "Hotel data cache cleared. Next search will re-fetch from Sanity API."}


# ---------------------------------------------------------------------------
# Hotel search endpoint
# Called by the agent's search_tools.py after running search_hotels()
# Also callable directly by the frontend for non-AI hotel discovery
# ---------------------------------------------------------------------------

@router.get("/hotels", summary="Search hotels")
async def search_hotels_endpoint(
    query: str = Query(default="", description="Natural language search query"),
    city: str = Query(default="", description="Filter by city (e.g. Goa, Jaipur)"),
    brand: str = Query(default="", description="Filter by brand (e.g. Taj, Vivanta)"),
    amenities: str = Query(default="", description="Comma-separated amenity keywords (e.g. spa,pool)"),
):
    """
    Search for hotels from the Redis-cached Sanity CMS data.

    The agent populates this cache at session start. This endpoint applies
    text-matching search logic over the cached catalog and returns the top 5
    matched hotels.

    **Response shape:**
    ```json
    { "type": "hotels", "data": [ { ...hotel }, ... ] }
    ```
    """
    engine = _get_redis()
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Redis unavailable — hotel search is temporarily down.",
        )
    hotels: list = engine.fetch(REDIS_HOTELS_KEY)

    if hotels is None:
        raise HTTPException(
            status_code=503,
            detail="Hotel catalog not available yet. The agent must run a session first to populate the cache.",
        )

    # Apply simple search/filter logic over the cached hotel list
    query_lower = query.lower().strip()
    city_lower = city.lower().strip()
    brand_lower = brand.lower().strip()
    amenity_terms = [a.strip().lower() for a in amenities.split(",") if a.strip()] if amenities else []

    scored: list[tuple[int, dict]] = []

    for hotel in hotels:
        score = 0
        name_lower = hotel.get("name", "").lower()
        desc_lower = hotel.get("description", "").lower()
        hotel_city = hotel.get("city", "").lower()
        hotel_state = hotel.get("state", "").lower()
        hotel_brand = hotel.get("brand", "").lower()
        facilities_text = " ".join(hotel.get("facilities", [])).lower()
        dining_text = " ".join(hotel.get("dining", [])).lower()

        # City filter (hard filter when specified)
        if city_lower:
            if city_lower in hotel_city or city_lower in hotel_state:
                score += 10
            elif city_lower in name_lower:
                score += 5
            else:
                continue

        # Brand filter (hard filter when specified)
        if brand_lower:
            if brand_lower in hotel_brand:
                score += 8
            elif brand_lower in name_lower:
                score += 4
            else:
                continue

        # Query matching
        if query_lower:
            for word in query_lower.split():
                if len(word) < 3:
                    continue
                if word in name_lower:
                    score += 5
                if word in hotel_city or word in hotel_state:
                    score += 4
                if word in desc_lower:
                    score += 2
                if word in facilities_text:
                    score += 3
                if word in dining_text:
                    score += 2
                if word in hotel_brand:
                    score += 3

        # Amenity matching
        for term in amenity_terms:
            if term in facilities_text or term in desc_lower:
                score += 4

        if hotel.get("is_featured"):
            score += 1
        if hotel.get("room_count", 0) > 0:
            score += 1

        if score > 0 or not (query_lower or city_lower or brand_lower or amenity_terms):
            scored.append((score, hotel))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = [h for _, h in scored[:5]]

    return {"type": "hotels", "data": results}


# ---------------------------------------------------------------------------
# Rooms for a specific hotel
# Called by the agent's search_tools.py after the guest picks a hotel
# ---------------------------------------------------------------------------

@router.get("/hotels/{hotel_id}/rooms", summary="Get rooms for a specific hotel")
async def get_hotel_rooms_endpoint(
    hotel_id: str,
):
    """
    Return all room types for a specific hotel from the Redis-cached Sanity CMS data.

    **Response shape:**
    ```json
    { "type": "rooms", "hotel_id": "...", "hotel_name": "...", "data": [ { ...room }, ... ] }
    ```
    """
    engine = _get_redis()
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Redis unavailable — hotel rooms are temporarily unavailable.",
        )
    hotels: list = engine.fetch(REDIS_HOTELS_KEY)
    rooms_by_hotel: dict = engine.fetch(REDIS_ROOMS_KEY)

    if hotels is None or rooms_by_hotel is None:
        raise HTTPException(
            status_code=503,
            detail="Hotel catalog not available yet. The agent must run a session first to populate the cache.",
        )

    # Resolve hotel name
    hotel_name = ""
    for h in hotels:
        if h.get("hotel_id") == hotel_id:
            hotel_name = h.get("name", "")
            break

    if not hotel_name:
        raise HTTPException(status_code=404, detail=f"Hotel '{hotel_id}' not found in cache.")

    rooms = rooms_by_hotel.get(hotel_id, [])
    return {
        "type": "rooms",
        "hotel_id": hotel_id,
        "hotel_name": hotel_name,
        "data": rooms,
    }
