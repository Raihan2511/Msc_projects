
from pydantic import BaseModel
from typing import Dict, Optional,Literal

class BaseRequest(BaseModel):
    
    source: Literal["web", "call"] = "web"

class BotSessionRequest(BaseModel):
    room_name: str
    participant_name: Optional[str] = "User"
    language: Optional[str] = "English"

    class Config:
        json_schema_extra = {
            "example": {
                "room_name": "meeting-room-123",
                "participant_name": "John Doe",
                "source": "web"
            }
        }


class BotSessionResponse(BaseModel):
    status: str
    session_id: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "status": "Running",
                "session_id": "abc123-def456-ghi789"
            }
        }


class StopBotRequest(BaseModel):
    session_id: str

    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "abc123-def456-ghi789"
            }
        }
