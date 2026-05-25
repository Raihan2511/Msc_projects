"""Main entry point for the hotel booking bot."""
import json
import asyncio
from typing import Optional, Dict
from dotenv import load_dotenv
from loguru import logger
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.pipeline.runner import PipelineRunner
import asyncio
from fastapi import FastAPI, HTTPException,WebSocket
from fastapi.middleware.cors import CORSMiddleware
import uuid
from src.bot import (
    create_services,
    create_pipeline,
    create_transport,
    setup_event_handlers,
    setup_llm_handlers
)
from models.bot import (
    BotSessionRequest,
    BotSessionResponse,
    StopBotRequest
)
from pipecat.processors.transcript_processor import TranscriptProcessor
from pipecat.processors.frameworks.rtvi import RTVIProcessor, RTVIConfig
from pipecat.observers.loggers.transcription_log_observer import TranscriptionLogObserver
from pipecat.observers.loggers.user_bot_latency_log_observer import UserBotLatencyLogObserver
from src.bot.core.coordinator import create_unified_multi_agent_system
from src.bot.processors.langgraph import UnifiedLanggraphProcessor
from config.config_loader import get_secrets
from twilio.rest import Client

import os
load_dotenv(override=True)

# Twilio credentials
account_sid = os.getenv("TWILIO_ACCOUNT_SID") or os.getenv("account_sid")
auth_token  = os.getenv("TWILIO_AUTH_TOKEN") or os.getenv("auth_token")

if account_sid and auth_token:
    twilio_client = Client(account_sid, auth_token)
else:
    twilio_client = None

secrets = get_secrets()

logger.info("🚀 Starting Pipecat bot...")
logger.info("Loading AI models...")

app = FastAPI(
    title="Hotel Concierge Agent API",
    description="API for Hotel Concierge agent",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

running_sessions: Dict[str, asyncio.Task] = {}



@app.get("/")
async def root():
    """Health check and API info endpoint"""
    return {
        "status": "running",
        "message": "IHCL Agent API",
        "docs": "Visit /docs for interactive API documentation",
    }


async def run_bot(transport, room_name, session_id,language: Optional[str] = "English",source: str="web",websocket: WebSocket = None, from_number: str="Unknown"):
    """Run the hotel booking bot with the given transport."""
    logger.info(f"Starting bot for session {session_id}(source={source})")

    

    from_number = str(from_number)
    logger.info(f"Telephony call from {from_number} using transport {source}")

    transcript = TranscriptProcessor()
    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))

    try:
        multi_agent_graph = create_unified_multi_agent_system(room_id=room_name,from_number=from_number)
        logger.info("✅ Unified multi-agent system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize unified multi-agent system: {e}")
        raise

    langgraph_processor = UnifiedLanggraphProcessor(
        graph=multi_agent_graph,
        init_state={
            "conversation_context": {},
            "user_data": {},
            "routing_history": []
        }
    )

    stt, tts = create_services(
        voice_id=secrets.get("ELEVENLABS_VOICE_ID"),
    )
    pipeline = create_pipeline(transport, stt, tts, langgraph_processor, transcript, room_name,source, rtvi)

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[
            TranscriptionLogObserver(),
            UserBotLatencyLogObserver(),
        ]
    )



    setup_event_handlers(transport, task, langgraph_processor, room_name=room_name)
    
    setup_llm_handlers(langgraph_processor,room_name,tts,source)

    runner = PipelineRunner()
    
    try:
        await runner.run(task)
    except asyncio.CancelledError:
        logger.info(f"Bot session {session_id} is being cancelled, cleaning up...")
        try:
            await asyncio.wait_for(task.stop(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning(f"Pipeline cleanup timed out for session {session_id}")
        except Exception as e:
            logger.error(f"Error during pipeline cleanup for session {session_id}: {e}")
        raise


async def bot(room: str, participant_name: str, session_id: str,language: Optional[str] = "English",source: str = "web", websocket: WebSocket = None, stream_sid: str = None,from_number: str="Unknown"):
    """Main bot entry point."""
    transport = None
    try:
        transport = create_transport(room,source, websocket, stream_sid)
        await run_bot(transport, room, session_id,language=language,source=source,websocket=websocket,from_number=from_number)
    except asyncio.CancelledError:
        logger.info(f"Bot session {session_id} was cancelled")
        raise
    except Exception as e:
        logger.error(f"Bot session {session_id} failed: {e}")
        raise
    finally:
        if transport:
            try:
                if hasattr(transport, 'close'):
                    await transport.close()
                elif hasattr(transport, 'cleanup'):
                    await transport.cleanup()
            except Exception as e:
                logger.warning(f"Error cleaning up transport for session {session_id}: {e}")
        
        if session_id in running_sessions:
            del running_sessions[session_id]
            logger.info(f"Cleaned up session {session_id}")


@app.post("/start", response_model=BotSessionResponse)
async def start_bot(request: BotSessionRequest):
    """
    Start a new bot session in a LiveKit room.

    Payload:
    - **room_name**: The name of the LiveKit room to create/join
    - **participant_name**: The name of the participant (default: "User")

    Returns the session ID and status for tracking the bot session.
    """
    room_name = request.room_name
    participant_name = request.participant_name
    language = request.language if request.language else "English"
    session_id = str(uuid.uuid4())
    task = asyncio.create_task(bot(room=room_name, participant_name=participant_name, session_id=session_id, language=language))
    running_sessions[session_id] = task
    
    logger.info(f"Started bot session {session_id} for room {room_name}")

    return {
        "status": "Running",
        "session_id": session_id
    }


@app.post("/stop")
async def stop_bot(request: StopBotRequest):
    """
    Stop a running bot session.

    Payload:
    - **session_id**: The unique session ID returned from the /start endpoint

    Returns the status of the stop operation.
    """
    session_id = request.session_id
    
    if session_id not in running_sessions:
        raise HTTPException(
            status_code=404, 
            detail=f"Bot session {session_id} not found or already stopped"
        )
    
    task = running_sessions[session_id]
    
    if task.done():
        del running_sessions[session_id]
        return {"status": "Already stopped", "session_id": session_id}
    
    logger.info(f"Stopping bot session {session_id}")
    
    task.cancel()
    
    try:
        await asyncio.wait_for(task, timeout=10.0)
    except asyncio.CancelledError:
        logger.info(f"Successfully cancelled bot session {session_id}")
    except asyncio.TimeoutError:
        logger.warning(f"Timeout waiting for session {session_id} to stop, forcing cleanup")
    except Exception as e:
        logger.error(f"Error stopping session {session_id}: {e}")
    
    if session_id in running_sessions:
        del running_sessions[session_id]
    
    return {"status": "Stopped", "session_id": session_id}


@app.get("/sessions")
async def list_sessions():
    """
    List all currently running bot sessions.
    
    Returns a list of active session IDs and their status.
    """
    sessions = {}
    for session_id, task in running_sessions.items():
        if task.done():
            status = "Completed"
        elif task.cancelled():
            status = "Cancelled"
        else:
            status = "Running"
        sessions[session_id] = {"status": status}
    
    return {"sessions": sessions, "total": len(sessions)}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    stream_sid = None
    from_number = "Unknown"
    try:
        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)

            if data.get("event") == "start":
                callsid = data["start"].get("callSid")
                stream_sid = data["start"].get("streamSid")
                from_number = twilio_client.calls.get(callsid).fetch()._from
                break

        if not stream_sid:
            logger.error("No streamSid from Twilio")
            return

        session_id = str(uuid.uuid4())
        asyncio.create_task(
            bot(
                room="twilio-room",
                participant_name="Caller",
                session_id=session_id,
                source="call",
                websocket=websocket,
                stream_sid=stream_sid,
                from_number=from_number
            )
        )
        await asyncio.Future()  

    except Exception as e:
        logger.error(f"Twilio WebSocket error: {e}")




if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
