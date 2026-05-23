"""Search tools for hotel discovery."""

import asyncio
import json
import os
import uuid
import requests
from loguru import logger
from langchain_core.tools import tool
import httpx

from src.services.session import RedisSessionStore
from src.bot.utils.fuzzy_matching import find_best_match
from src.retrieval.retrievers.hotel_retriever import search_hotel_by_name as _vector_search
from .taj_data_loader import (
    search_hotels as _search_hotels,
    get_rooms_for_hotel as _get_rooms,
    get_hotel_by_id as _get_hotel,
    get_all_hotels as _get_all_hotels,
)

API_BASE_URL = os.getenv("API_URL", "http://api:8000")
HOTEL_REDIS_TTL = 1800

# Module-level cache: maps room_id → (hotels_list, redis_key, lk_room)
# Populated by search_taj_hotels; flushed by push_hotels_to_frontend()
_pending_hotel_push: dict[str, tuple[list, str, str]] = {}


def _get_redis() -> RedisSessionStore | None:
    redis_host = os.getenv("REDIS_HOST", "redis")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    redis_db = int(os.getenv("REDIS_DB", "0"))
    redis_password = os.getenv("REDIS_PASSWORD")
    try:
        return RedisSessionStore(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
        )
    except Exception:
        if redis_host != "localhost":
            try:
                return RedisSessionStore(
                    host="localhost",
                    port=redis_port,
                    db=redis_db,
                    password=redis_password,
                )
            except Exception as e:
                logger.warning(f"Redis unavailable: {e}")
                return None
        logger.warning("Redis unavailable using configured host")
        return None


async def _push_to_frontend(room_name: str, topic: str, payload: str | dict) -> None:
    try:
        from livekit.api import LiveKitAPI
        from livekit.protocol.room import SendDataRequest

        data_to_send = payload if isinstance(payload, str) else json.dumps(payload)
        encoded = data_to_send.encode()
        async with LiveKitAPI() as api:
            await api.room.send_data(
                send=SendDataRequest(
                    room=room_name,
                    data=encoded,
                    topic=topic,
                )
            )
        logger.info(
            f"[DataChannel] ✅ topic='{topic}' → room='{room_name}' ({len(encoded)} bytes)"
        )
    except Exception as e:
        logger.warning(
            f"[DataChannel] ⚠️ Failed to send topic='{topic}' to room='{room_name}': {e}"
        )


def push_hotels_to_frontend(room_id: str) -> None:
    """Flush the cached hotel data to the LiveKit frontend. Called by post_search_handler."""
    entry = _pending_hotel_push.pop(room_id, None)
    if not entry:
        logger.warning(f"[DataChannel] No pending hotel data for room_id={room_id}")
        return
    hotels, redis_key, lk_room = entry
    _send_livekit_now(lk_room, "hotels", redis_key)
    logger.info(f"[DataChannel] Flushed hotel cards to frontend ({len(hotels)} hotels)")


def _send_livekit_now(room_name: str, topic: str, payload: str | dict) -> None:
    try:
        try:
            running_loop = asyncio.get_running_loop()
            running_loop.create_task(_push_to_frontend(room_name, topic, payload))
        except RuntimeError:
            asyncio.run(_push_to_frontend(room_name, topic, payload))
    except Exception as e:
        logger.warning(f"[DataChannel] Could not schedule LiveKit push for topic='{topic}': {e}")


def _format_hotel_results(hotels: list[dict]) -> str:
    if not hotels:
        return "No hotels found matching your search criteria."
    lines = [f"Found {len(hotels)} hotel(s):\n"]
    for i, h in enumerate(hotels, 1):
        desc = h.get('description') or ''
        if desc and '. ' in desc:
            desc = desc.split('. ')[0] + '.'
        lines.append(f"{i}. {h['name']} | {h['city']} — {desc}")
    
    lines.append("\n[Hidden ID mapping for your tool calls - DO NOT read aloud]:")
    for h in hotels:
        lines.append(f"- {h['name']}: {h['hotel_id']}")
            
    return "\n".join(lines)


def _format_room_results(rooms: list[dict], hotel_name: str) -> str:
    if not rooms:
        return f"No rooms found for {hotel_name}."
    lines = [f"Rooms at {hotel_name} ({len(rooms)} room types):\n"]
    for i, r in enumerate(rooms, 1):
        # Include actual data so the model doesn't hallucinate amenities
        amenities = ", ".join(r['amenities'][:4]) if r.get('amenities') else 'N/A'
        highlights = ", ".join(r['highlights'][:2]) if r.get('highlights') else ''
        desc = r.get('description') or ''
        if desc and '. ' in desc:
            desc = desc.split('. ')[0] + '.'
        lines.append(
            f"{i}. {r['name']} | {r.get('bed_type','?')} | {r.get('size','?')} | Capacity: {r.get('capacity','?')}\n"
            f"   Highlights: {highlights or 'N/A'}\n"
            f"   Amenities: {amenities}\n"
            f"   Desc: {desc}"
        )
    return "\n".join(lines)


def create_search_tools(room_id: str, livekit_room_name: str | None = None):
    """Create room-scoped search tools. Returns (search_taj_hotels, get_hotel_rooms).

    Flow:
      1. Agent calls tool with search params
      2. Tool fetches data from the api service (GET /hotels or GET /hotels/{id}/rooms)
         which reads from the shared Redis cache
      3. Tool pushes the structured JSON to the LiveKit data channel (topic: hotels/rooms)
         so the frontend can render cards immediately
      4. Tool returns a text summary to the LLM for verbal response

    Args:
        room_id: Session/room ID used to scope the hotel data cache.
        livekit_room_name: LiveKit room name for data channel pushes.
                           Falls back to room_id when not provided.
    """
    _lk_room = livekit_room_name or room_id

    @tool
    def search_taj_hotels(query: str, city: str = "", brand: str = "", amenities: str = "") -> str:
        """Search for hotels hotels based on location, brand, amenities, or general query.

        Use this when a guest wants to:
        - Find hotels in a specific city or region (e.g., "Hotels in Goa", "Jaipur properties")
        - Search for hotels with specific amenities (e.g., "pool", "spa", "beach", "pet-friendly")
        - Look up a specific property by name (e.g., "Taj Exotica Goa")
        - Discover hotels for an occasion (e.g., "wedding venues", "honeymoon", "business trip")
        - Filter by brand (e.g., "Vivanta", "Ginger", "Taj", "SeleQtions")

        After finding hotels the structured data is automatically pushed to the frontend
        via the LiveKit data channel (topic: "hotels") so the UI can render hotel cards
        alongside your spoken recommendation.

        Args:
            query: The guest's search query in natural language
            city: Specific city to filter by (optional, e.g., "Jaipur", "Mumbai", "Goa")
            brand: Brand filter (optional, e.g., "Taj", "Vivanta", "Ginger", "SeleQtions")
            amenities: Comma-separated amenity keywords (optional, e.g., "spa,pool,beach")

        Returns:
            Formatted string with matching hotel results including hotel IDs for follow-up
        """
        logger.info(
            f"[SearchTool] search_taj_hotels | query={query!r} city={city!r} "
            f"brand={brand!r} amenities={amenities!r} room_id={room_id}"
        )

        # Step 1: Semantic search if a specific name/query is provided
        hotels: list[dict] = []
        if query and not city and not brand and not amenities:
            logger.info("[SearchTool] Using semantic vector search for query")
            candidates = []
            try:
                vector_results = _vector_search(query, limit=3)
                if vector_results:
                    candidates = vector_results
            except Exception as exc:
                logger.warning(f"[SearchTool] Vector search error: {exc}")

            if not candidates:
                logger.info("[SearchTool] Falling back to fuzzy matching for query")
                all_raw = _get_all_hotels(room_id)
                indexed = [(i, {"name": h["name"], **h}) for i, h in enumerate(all_raw)]
                _, _, all_scored = find_best_match(query, indexed, threshold=0.55)
                for score, idx, data in all_scored[:3]:
                    if score >= 0.55:
                        candidates.append({"hotel_id": data["hotel_id"]})

            if candidates:
                for c in candidates:
                    h_full = _get_hotel(room_id, c["hotel_id"])
                    if h_full:
                        hotels.append(h_full)

        # Step 2: Try fetching from the api service if no vector matches
        if not hotels:
            params = {}
            if query: params["query"] = query
            if city: params["city"] = city
            if brand: params["brand"] = brand
            if amenities: params["amenities"] = amenities

            try:
                resp = httpx.get(f"{API_BASE_URL}/hotels", params=params, timeout=10.0)
                resp.raise_for_status()
                hotels = resp.json().get("data", [])
                logger.info(f" 🔥 [API] Fetched {len(hotels)} hotels from {API_BASE_URL}/hotels")
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    logger.warning(f"No hotels found for query: {query}")
                    return f"I couldn't find any hotels matching '{query}'. Could you try a different city or brand?"
                logger.error(f"API error: {e}")
            except Exception as e:
                logger.warning(f"[API] Failed to fetch hotels from api service: {e}. Falling back to local loader.")

        # Step 3: Fallback to local data loader if api service is unavailable
        if not hotels:
            logger.info("[SearchTool] Falling back to local taj_data_loader")
            amenity_list = (
                [a.strip() for a in amenities.split(",") if a.strip()] if amenities else None
            )
            hotels = _search_hotels(
                room_id=room_id, query=query, city=city, brand=brand, amenities=amenity_list
            )

        # Step 3: Cache hotel data — post_search_handler decides whether to push to frontend.
        # This prevents showing hotel cards when we're about to auto-handoff to the room agent.
        if hotels and _lk_room:
            redis_key = f"hotel_concierge:hotels:{room_id}:{uuid.uuid4().hex[:8]}"
            redis_store = _get_redis()
            if redis_store:
                try:
                    redis_store.store(redis_key, hotels, expire_seconds=HOTEL_REDIS_TTL)
                    logger.info(f"Stored hotels in Redis: {redis_key}")
                except Exception as e:
                    logger.warning(f"Failed to store hotels in Redis: {e}")
            # Cache for post_search_handler to flush or discard
            _pending_hotel_push[room_id] = (hotels, redis_key, _lk_room)
            logger.info(f"[SearchTool] Cached {len(hotels)} hotels for room_id={room_id} (pending frontend push)")

        return _format_hotel_results(hotels)

    @tool
    def get_hotel_rooms(hotel_id: str, hotel_name: str = "") -> str:
        """Get all available room types for a specific hotel after the guest has selected it.

        Use this when the guest has chosen a hotel from the search results and wants to see
        the room options available at that property.

        After fetching rooms the structured data is automatically pushed to the frontend
        via the LiveKit data channel (topic: "rooms") so the UI can render room cards
        alongside your spoken presentation.

        Args:
            hotel_id: The unique hotel identifier (from the search results)
            hotel_name: The hotel name for display context (optional)

        Returns:
            Formatted string with all room types, their amenities, bed types, sizes, and highlights
        """
        logger.info(
            f"[SearchTool] get_hotel_rooms | hotel_name={hotel_name!r} "
            f"hotel_id={hotel_id!r} room_id={room_id}"
        )

        # Step 1: Try fetching from the api service (GET /hotels/{hotel_id}/rooms)
        rooms = []
        resolved_name = ""
        try:
            resp = httpx.get(f"{API_BASE_URL}/hotels/{hotel_id}/rooms", timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            rooms = data.get("data", [])
            resolved_name = data.get("hotel_name", "")
            logger.info(f"[API] Fetched {len(rooms)} rooms for hotel {hotel_id} from api service")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return f"I couldn't find a hotel with ID '{hotel_id}'. Please check the hotel name or try searching again."
            logger.error(f"API error fetching rooms for {hotel_id}: {e}")
        except Exception as e:
            logger.warning(f"[API] Failed to fetch rooms from api service: {e}. Falling back to local loader.")

        # Step 2: Fallback to local data loader if api service is unavailable
        if not rooms:
            logger.info("[SearchTool] Falling back to local taj_data_loader for rooms")
            if not hotel_name:
                hotel = _get_hotel(room_id=room_id, hotel_id=hotel_id)
                hotel_name = hotel["name"] if hotel else "Unknown Hotel"
            rooms = _get_rooms(room_id=room_id, hotel_id=hotel_id)
        else:
            hotel_name = resolved_name or hotel_name

        # Step 3: Push room data to frontend via LiveKit data channel (topic: "rooms")
        if rooms and _lk_room:
            # Store in Redis
            redis_key = f"hotel_concierge:rooms:{room_id}:{hotel_id}:{uuid.uuid4().hex[:8]}"
            redis_store = _get_redis()
            if redis_store:
                try:
                    redis_store.store(redis_key, rooms, expire_seconds=HOTEL_REDIS_TTL)
                    logger.info(f"Stored rooms in Redis: {redis_key}")
                except Exception as e:
                    logger.warning(f"Failed to store rooms in Redis: {e}")


            _send_livekit_now(_lk_room, "rooms", redis_key)


        return _format_room_results(rooms, hotel_name)

    return search_taj_hotels, get_hotel_rooms


def create_room_tools(room_id: str, livekit_room_name: str | None = None):
    """Create room-scoped tools for the Room Agent.
    
    Returns:
        (search_taj_hotels, get_hotel_rooms)
    """
    return create_search_tools(room_id, livekit_room_name)


__all__ = ["create_search_tools", "create_room_tools"]
