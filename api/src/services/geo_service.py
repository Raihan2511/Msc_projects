import math
import httpx
import os
import logging
from typing import  Dict
from src.services.session_store import RedisSessionStore

logger = logging.getLogger(__name__)

# Initialize Redis store for caching geocoding results
redis_host = os.getenv("REDIS_HOST", "redis")
redis_port = int(os.getenv("REDIS_PORT", "6379"))
redis_db = int(os.getenv("REDIS_DB", "0"))
redis_password = os.getenv("REDIS_PASSWORD")

try:
    redis_store = RedisSessionStore(
        host=redis_host,
        port=redis_port,
        db=redis_db,
        password=redis_password
    )
except Exception:
    logger.warning("Redis not available for geo caching, falling back to live calls only")
    redis_store = None

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    """
    # convert decimal degrees to radians 
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])

    # haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a)) 
    r = 6371 # Radius of earth in kilometers. Use 3956 for miles
    return c * r

async def get_coordinates(query: str) -> Dict[str, float]:
    """
    Get latitude and longitude for a given query using Nominatim API.
    Results are cached in Redis to minimize API calls.
    """
    cache_key = f"geo_cache:{query.lower().strip()}"
    
    # 1. Try to fetch from Redis cache
    if redis_store:
        cached_coords = redis_store.fetch(cache_key)
        if cached_coords:
            logger.info(f"Cache hit for geocoding query: {query}")
            return cached_coords

    # 2. If not in cache, call Nominatim API
    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": query,
        "format": "json",
        "limit": 1
    }
    headers = {
        "User-Agent": "Hotel-Concierge-Agent/1.0"
    }
    
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
            
            if not data:
                return None
                
            coords = {
                "lat": float(data[0]["lat"]),
                "lon": float(data[0]["lon"])
            }

            # 3. Store result in Redis cache for 30 days (2592000 seconds)
            if redis_store:
                redis_store.store(cache_key, coords, expire_seconds=2592000)
                logger.info(f"Cached geocoding result for query: {query}")
                
            return coords
    except Exception as e:
        logger.error(f"Error during geocoding for query '{query}': {e}")
        return None
