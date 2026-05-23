"""Hotel data loader — fetches from Sanity API, caches in Redis, scoped per room."""

import json
import os
from loguru import logger
import requests

from src.services.session import RedisSessionStore

# Sanity CMS API endpoint
SANITY_API_URL = (
    "https://ocl5w36p.api.sanity.io/v2025-09-23/data/query/prod5"
    "?query=*%5B_type%3D%3D%22hotel%22+%26%26+brandName+match+%22*%22%5D%7B%0A"
    "++_id%2C%0A++_createdAt%2C%0A++_updatedAt%2C%0A++brandName%2C%0A++hotelName%2C%0A"
    "++hotelDescription%2C%0A++hotelAddress-%3E%7B%0A++...%0A++%7D%2C%0A++hotelContact-%3E%7B%0A"
    "+++...%0A++%7D%2C%0A++hotelFacilities-%3E%7B%0A...++%7D%2C%0A++hotelGallery-%3E%7B%0A"
    "...++%7D%2C%0A++hotelRooms-%3E%7B%0A...++%7D%2C%0A++hotelAttractions-%3E%7B%0A"
    "++++_ref%0A++%7D%2C%0A++hotelOffers-%3E%7B%0A...++%7D%2C%0A++hotelEvents-%3E%7B%0A"
    "...++%7D%2C%0A++hotelSignatureDining-%3E%7B%0A...++%7D%2C%0A++hotelOverview-%3E%7B%0A"
    "...++%7D%2C%0A++hotelAvailability-%3E%7B%0A...++%7D%2C%0A++hotelHighlights-%3E%7B%0A"
    "...++%7D%2C%0A++identifier%2C%0A++isFeatured%2C%0A++isDayUseCaseEnabled%2C%0A++score%0A"
    "%7D%0A&perspective=drafts"
)

# Redis keys and TTL
REDIS_HOTELS_KEY = "hotel_concierge:hotels"
REDIS_ROOMS_KEY = "hotel_concierge:rooms"
REDIS_TTL = 86400  # 24 hours

# Per-room in-memory data
_hotels_by_room: dict[str, list[dict]] = {}
_rooms_by_hotel_by_room: dict[str, dict[str, list[dict]]] = {}

def sanity_image_url(asset_id: str) -> str:
    project = "ocl5w36p"
    dataset = "prod5"

    if not asset_id.startswith("image-"):
        return asset_id

    parts = asset_id.replace("image-", "").split("-")
    if len(parts) < 3:
        return asset_id

    img_id, size, ext = parts[0], parts[1], parts[2]

    return f"https://cdn.sanity.io/images/{project}/{dataset}/{img_id}-{size}.{ext}"

def _get_redis() -> RedisSessionStore | None:
    """Get a Redis connection, returning None if unavailable."""
    try:
        return RedisSessionStore(host="redis", port=6379, db=0)
    except Exception:
        try:
            return RedisSessionStore(host="localhost", port=6379, db=0)
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}")
            return None


def _extract_facilities(hotel: dict) -> list[str]:
    """Extract facility names from hotelFacilities.facilityDetails."""
    fac = hotel.get("hotelFacilities") or {}
    details = fac.get("facilityDetails") or []
    facilities = []
    for detail in details:
        title = detail.get("title", "")
        if title:
            facilities.append(title)
        for item in detail.get("list") or []:
            val = item.get("item", "")
            if val:
                facilities.append(val.strip())
    return facilities


def _extract_dining(hotel: dict) -> list[str]:
    """Extract dining venue names from hotelSignatureDining."""
    dining = hotel.get("hotelSignatureDining") or {}
    rooms = dining.get("diningRooms") or []
    names = []
    for d in rooms:
        title = (d.get("basicInfo") or {}).get("title", "")
        if title:
            names.append(title.strip())
    return names


def _extract_room(room: dict) -> dict:
    """Flatten a single roomsList entry into a clean dict."""
    basic = room.get("basicInfo") or {}
    modal = room.get("roomModalDetails") or {}

    # Flatten amenities from nested categories
    amenities = []
    for cat in modal.get("amenities") or []:
        for item in cat.get("items") or []:
            cleaned = item.replace("\u200b", "").strip()
            if cleaned:
                amenities.append(cleaned)

    # Extract specifications (size, capacity, bed type)
    specs = {}
    for spec in modal.get("specifications") or []:
        value = (spec.get("value") or "").strip()
        if value:
            val_lower = value.lower()
            if "sq" in val_lower:
                specs["size"] = value
            elif "guest" in val_lower or "adult" in val_lower:
                specs["capacity"] = value
            elif any(b in val_lower for b in ("king", "twin", "queen", "double", "single", "bed")):
                specs["bed_type"] = value
            else:
                specs.setdefault("other", []).append(value)

    # Extract images (store as Sanity _ref for now)
    images = []
    for media in basic.get("media") or []:
        asset = media.get("imageAsset") or {}
        for img in asset.get("largeImage") or asset.get("image") or []:
            ref = (img.get("asset") or {}).get("_ref", "")
            if ref:
                images.append(sanity_image_url(ref))

    return {
        "room_code": room.get("roomCode", ""),
        "name": (basic.get("title") or "").strip(),
        "description": (basic.get("description") or "").strip(),
        "amenities": amenities,
        "highlights": modal.get("highlights") or [],
        "bed_type": specs.get("bed_type", ""),
        "size": specs.get("size", ""),
        "capacity": specs.get("capacity", ""),
        "images": images,
    }


def _extract_composite_rooms(hotel_rooms: dict) -> list[dict]:
    """Extract rooms from compositeRoom entries (villas, estates)."""
    composite = hotel_rooms.get("compositeRoom") or []
    rooms = []
    for entry in composite:
        room_code = entry.get("roomCode", "")
        title = (entry.get("title") or "").strip()
        description = (entry.get("description") or "").strip()

        # Merge info from roomInfoDetails
        amenities = []
        highlights = []
        bed_type = ""
        capacity = ""
        size = ""
        images = []

        for detail in entry.get("roomInfoDetails") or []:
            basic = detail.get("basicInfo") or {}
            modal = detail.get("roomModalDetails") or {}

            # Specs from basicInfo.specifications
            for spec in basic.get("specifications") or []:
                value = (spec.get("value") or "").strip()
                if value:
                    val_lower = value.lower()
                    if "sq" in val_lower:
                        size = size or value
                    elif "guest" in val_lower or "adult" in val_lower:
                        capacity = capacity or value
                    elif any(b in val_lower for b in ("king", "twin", "queen", "double", "single", "bed")):
                        bed_type = bed_type or value

            # Amenities
            for cat in modal.get("amenities") or []:
                for item in cat.get("items") or []:
                    cleaned = item.replace("\u200b", "").strip()
                    if cleaned and cleaned not in amenities:
                        amenities.append(cleaned)

            highlights.extend(modal.get("highlights") or [])

            # Images
            for media in basic.get("media") or []:
                asset = media.get("imageAsset") or {}
                for img in asset.get("largeImage") or asset.get("image") or []:
                    ref = (img.get("asset") or {}).get("_ref", "")
                    if ref:
                        images.append(sanity_image_url(ref))

        rooms.append({
            "room_code": room_code,
            "name": title,
            "description": description,
            "amenities": amenities,
            "highlights": highlights,
            "bed_type": bed_type,
            "size": size,
            "capacity": capacity,
            "images": images,
        })
    return rooms


def _process_raw_results(results: list[dict]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Parse raw Sanity API results. Returns (hotels, rooms_by_hotel)."""
    hotels = []
    rooms_by_hotel = {}

    for entry in results:
        hotel_id = entry.get("_id", "")
        addr = entry.get("hotelAddress") or {}

        hotel = {
            "hotel_id": hotel_id,
            "name": (entry.get("hotelName") or "").strip(),
            "brand": (entry.get("brandName") or "").strip(),
            "description": (entry.get("hotelDescription") or "").strip(),
            "city": (addr.get("city") or "").strip(),
            "state": (addr.get("state") or "").strip(),
            "country": (addr.get("country") or "").strip(),
            "address": (addr.get("addressLine1") or "").strip(),
            "latitude": addr.get("latitude"),
            "longitude": addr.get("longitude"),
            "facilities": _extract_facilities(entry),
            "dining": _extract_dining(entry),
            "is_featured": entry.get("isFeatured", False),
        }

        # Extract rooms
        hotel_rooms_data = entry.get("hotelRooms") or {}
        rooms_list = hotel_rooms_data.get("roomsList") or []
        rooms = [_extract_room(r) for r in rooms_list]

        # Also include composite rooms (villas/estates) if no roomsList
        if not rooms:
            rooms = _extract_composite_rooms(hotel_rooms_data)

        hotel["room_count"] = len(rooms)
        hotels.append(hotel)
        if rooms:
            rooms_by_hotel[hotel_id] = rooms

    logger.info(f"Processed {len(hotels)} hotels, {len(rooms_by_hotel)} with rooms")
    return hotels, rooms_by_hotel


def _fetch_from_sanity() -> list[dict] | None:
    """Fetch hotel data from local sanity_data.json file."""
    try:
        logger.info("loading hotel data from local sanity_data.json...")
        file_path = "sanity_data.json"
        if not os.path.exists(file_path):
            logger.error(f"Local file {file_path} not found")
            return None
            
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        results = data.get("result") or []
        if results:
            logger.info(f"Loaded {len(results)} hotels from local JSON")
            return results
            
        logger.warning("Local JSON file returned empty results")
        return None
    except Exception as e:
        logger.error(f"Failed to load from local JSON: {e}")
        return None



def _ensure_redis_cache() -> tuple[list[dict], dict[str, list[dict]]] | None:
    """Ensure the global Redis cache is populated. Returns (hotels, rooms_by_hotel) or None."""
    redis_store = _get_redis()
    if not redis_store:
        return None

    # Check if global cache exists
    cached_hotels = redis_store.fetch(REDIS_HOTELS_KEY)
    if cached_hotels and isinstance(cached_hotels, list):
        cached_rooms = redis_store.fetch(REDIS_ROOMS_KEY)
        rooms = cached_rooms if isinstance(cached_rooms, dict) else {}
        logger.info(f"Loaded {len(cached_hotels)} hotels from Redis cache")
        return cached_hotels, rooms

    # Cache miss — fetch from Sanity API and populate
    results = _fetch_from_sanity()
    if not results:
        return None

    hotels, rooms_by_hotel = _process_raw_results(results)
    try:
        redis_store.store(REDIS_HOTELS_KEY, hotels, expire_seconds=REDIS_TTL)
        redis_store.store(REDIS_ROOMS_KEY, rooms_by_hotel, expire_seconds=REDIS_TTL)
        logger.info(f"Cached {len(hotels)} hotels in Redis (TTL={REDIS_TTL}s)")
    except Exception as e:
        logger.warning(f"Failed to cache hotel data in Redis: {e}")

    return hotels, rooms_by_hotel


def load_taj_data(room_id: str = "default"):
    """Load hotel data for a specific room session. Redis cache -> Sanity API."""
    if room_id in _hotels_by_room:
        return  # Already loaded for this room

    data = _ensure_redis_cache()
    if not data:
        logger.error(f"No hotel data available for room {room_id}")
        return

    hotels, rooms_by_hotel = data
    _hotels_by_room[room_id] = hotels
    _rooms_by_hotel_by_room[room_id] = rooms_by_hotel
    logger.info(f"Loaded {len(hotels)} hotels into memory for room {room_id}")


def cleanup_room_data(room_id: str):
    """Clean up in-memory data for a disconnected room session."""
    removed = False
    if room_id in _hotels_by_room:
        del _hotels_by_room[room_id]
        removed = True
    if room_id in _rooms_by_hotel_by_room:
        del _rooms_by_hotel_by_room[room_id]
        removed = True
    if removed:
        logger.info(f"Cleaned up hotel data for room {room_id}")


def search_hotels(
    room_id: str = "default",
    query: str = "",
    city: str = "",
    brand: str = "",
    amenities: list[str] | None = None,
) -> list[dict]:
    """Search hotels using case-insensitive text matching. Returns top 5 matches."""
    logger.info("Loading Taj Data...")

    load_taj_data(room_id)

    hotels = _hotels_by_room.get(room_id, [])
    query_lower = query.lower().strip()
    city_lower = city.lower().strip()
    brand_lower = brand.lower().strip()
    amenity_terms = [a.strip().lower() for a in (amenities or []) if a.strip()]

    scored: list[tuple[int, dict]] = []

    for hotel in hotels:
        score = 0
        name_lower = hotel["name"].lower()
        desc_lower = hotel["description"].lower()
        hotel_city = hotel["city"].lower()
        hotel_state = hotel["state"].lower()
        hotel_brand = hotel["brand"].lower()
        facilities_text = " ".join(hotel["facilities"]).lower()
        dining_text = " ".join(hotel["dining"]).lower()

        # City filter (strong signal)
        if city_lower:
            if city_lower in hotel_city or city_lower in hotel_state:
                score += 10
            elif city_lower in name_lower:
                score += 5
            else:
                continue  # Hard filter: skip if city doesn't match

        # Brand filter
        if brand_lower:
            if brand_lower in hotel_brand:
                score += 8
            elif brand_lower in name_lower:
                score += 4
            else:
                continue  # Hard filter

        # Query matching
        if query_lower:
            words = query_lower.split()
            for word in words:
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

        # Bonus for featured hotels
        if hotel.get("is_featured"):
            score += 1

        # Bonus for hotels that actually have rooms
        if hotel["room_count"] > 0:
            score += 1

        if score > 0:
            scored.append((score, hotel))

    # Sort by score descending, return top 5
    scored.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in scored[:5]]


def get_rooms_for_hotel(room_id: str = "default", hotel_id: str = "") -> list[dict]:
    """Return all rooms for a specific hotel."""
    load_taj_data(room_id)
    return _rooms_by_hotel_by_room.get(room_id, {}).get(hotel_id, [])


def get_hotel_by_id(room_id: str = "default", hotel_id: str = "") -> dict | None:
    """Return a single hotel by its ID."""
    load_taj_data(room_id)
    for hotel in _hotels_by_room.get(room_id, []):
        if hotel["hotel_id"] == hotel_id:
            return hotel
    return None


def get_all_hotels(room_id: str = "default") -> list[dict]:
    """Return all hotels (for debugging)."""
    load_taj_data(room_id)
    return _hotels_by_room.get(room_id, [])
