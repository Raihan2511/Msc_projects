"""LiveKit room management API for creating video conferencing rooms."""
from fastapi.responses import HTMLResponse
from fastapi import Request
from fastapi import APIRouter, HTTPException
from livekit import api as lkapi
import uuid
import os
from pydantic import BaseModel
from typing import Any, Dict
from dotenv import load_dotenv
import requests
from src.services.session_store import RedisSessionStore

load_dotenv()
router = APIRouter()

@router.post("/create")
async def create_room(data: dict):
    """Create a new LiveKit room with user access token and start agent."""
    room_name = uuid.uuid4().hex
    api = lkapi.LiveKitAPI()
    await api.room.create_room(
        lkapi.CreateRoomRequest(
            name=room_name,
            empty_timeout=10*60,
            max_participants=2
        ),
    )
    access = lkapi.AccessToken(
        api_key=os.getenv("LIVEKIT_API_KEY"),
        api_secret=os.getenv("LIVEKIT_API_SECRET"),
    ).with_identity(
        identity="user"
    ).with_name(
        name="User"
    ).with_grants(
        lkapi.VideoGrants(
            room_join=True,
            room=room_name,
            can_subscribe=True,
            can_publish=True,
            can_publish_data=True
        )
    ).to_jwt()
    language = data.get("locale","English")
    # Start the agent in the room
    if language == "en":
        language = "English"
    elif language == "ko":
        language = "Korean"
    elif language == "ja":
        language = "Japanese"
    agent = requests.post(
        "http://agent:8001/start",
        json={"room_name": room_name,"participant_name":"Lotte","language":language}
    )
    if agent.status_code != 200:
        return {"error": "Failed to start agent"}
    else:
        agent_data = agent.json()
        return {
            "token" : access,
            "room_name": room_name,
            "agent": agent_data
        }
@router.post("/twilio")
async def twilio_entry():
    """Twilio calls this endpoint when a phone call starts."""
    return HTMLResponse(
        content=f"""<?xml version="1.0" encoding="UTF-8"?>
                <Response>
                <Say language="en">"This call may be monitored or recorded."</Say>
                <Connect>
                <Stream url="{os.getenv('TWILIO_STREAM_URL')}"/>
                </Connect>
                </Response>""",
       media_type="application/xml",
    )

class PushToLivekitRequest(BaseModel):
    room_id: str
    topic: str
    data: Dict[str, Any]


class FetchFromRedisRequest(BaseModel):
    redis_key: str


class SetRedisRequest(BaseModel):
    redis_key: str
    value: Any
    expire_seconds: int | None = None

@router.get("/fetch-from-redis")
async def fetch_from_redis(redis_key: str):
    redis_host = os.getenv("REDIS_HOST", "redis")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    redis_db = int(os.getenv("REDIS_DB", "0"))
    redis_password = os.getenv("REDIS_PASSWORD")
    engine = RedisSessionStore(
        host=redis_host,
        port=redis_port,
        db=redis_db,
        password=redis_password
    )
    data = engine.fetch(redis_key)
    if data is None:
        raise HTTPException(status_code=404, detail="Payload not found")
    return {"data": data}


@router.post("/set-redis")
async def set_redis(request: SetRedisRequest):
    redis_host = os.getenv("REDIS_HOST", "redis")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    redis_db = int(os.getenv("REDIS_DB", "0"))
    redis_password = os.getenv("REDIS_PASSWORD")
    engine = RedisSessionStore(
        host=redis_host,
        port=redis_port,
        db=redis_db,
        password=redis_password
    )
    stored = engine.store(request.redis_key, request.value, expire_seconds=request.expire_seconds)
    if not stored:
        raise HTTPException(status_code=500, detail="Failed to store payload in Redis")
    return {"status": "ok", "redis_key": request.redis_key}