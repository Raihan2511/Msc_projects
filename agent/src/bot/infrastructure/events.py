"""Event handlers for the hotel booking bot."""

import asyncio
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from loguru import logger
from pipecat.frames.frames import (
    TranscriptionFrame,
    BotInterruptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame
)
from pipecat.services.deepgram.stt import LiveResultResponse

from livekit.api import LiveKitAPI
from livekit.protocol.room import SendDataRequest
from pipecat.frames.frames import TTSSpeakFrame, EndFrame
from pipecat.processors.frame_processor import FrameDirection

from pipecat.services.deepgram.stt import DeepgramSTTService, LiveResultResponse


async def handle_user_idle(processor, retry_count):
    if retry_count == 1:
        # First attempt - gentle reminder
        await processor.push_frame(TTSSpeakFrame("Are you still there?"))
        return True  # Continue monitoring
    elif retry_count == 2:
        # Second attempt - more direct prompt
        await processor.push_frame(TTSSpeakFrame("Would you like to continue our conversation?"))
        return True  # Continue monitoring
    else:
        # Third attempt - end conversation
        await processor.push_frame(TTSSpeakFrame("I'll leave you for now. Have a nice day!"))
        await processor.push_frame(EndFrame(), FrameDirection.UPSTREAM)
        return False  # Stop monitoring


def setup_llm_handlers(llm, room_name, tts, source="web"):
    _api = LiveKitAPI() if source == "web" else None

    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        await tts.push_frame(
            TTSSpeakFrame(
                "Great!. Kindly Give me a moment to check and come back to you shortly."
            )
        )
        # Send custom message to frontend
        if source != "web" or not _api:
            return

        await _api.room.send_data(
            send=SendDataRequest(
                room=room_name,
                data="Processing".encode(),
                topic="status",
            )
        )


def setup_event_handlers(transport, task, langgraph_processor=None, room_name: str = None):
    """Setup event handlers for the transport."""

    def _collect_text_tokens(value) -> list[str]:
        """Collect lowercase text tokens recursively from payload."""
        tokens: list[str] = []
        if isinstance(value, dict):
            for k, v in value.items():
                tokens.extend(_collect_text_tokens(k))
                tokens.extend(_collect_text_tokens(v))
        elif isinstance(value, list):
            for item in value:
                tokens.extend(_collect_text_tokens(item))
        elif isinstance(value, str):
            tokens.append(value.lower())
        return tokens

    def _extract_interrupt_signal(payload: dict) -> bool:
        """Best-effort interruption detection across chat/activity/RTVI variants."""
        if not isinstance(payload, dict):
            return False

        nested = payload.get("data") if isinstance(payload.get("data"), dict) else {}

        # Explicit speaking flags
        if payload.get("is_user_speaking") is True:
            return True
        if nested.get("is_user_speaking") is True:
            return True

        # Common type/event names used by RTVI or client adapters
        msg_type = str(payload.get("type", "")).lower()
        event_name = str(payload.get("event", "")).lower()
        action_name = str(payload.get("action", "")).lower()
        text_tokens = _collect_text_tokens(payload)
        tokens = " ".join([msg_type, event_name, action_name] + text_tokens)
        interruption_markers = (
            "interrupt",
            "started-speaking",
            "started_speaking",
            "start-speaking",
            "start_speaking",
            "speaking-started",
            "speaking_started",
            "user-speaking",
            "user_speaking",
        )

        return any(marker in tokens for marker in interruption_markers)

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(transport, participant_id):
        # Set participant ID for Langfuse user tracking
        if langgraph_processor and hasattr(langgraph_processor, 'set_participant_id'):
            langgraph_processor.set_participant_id(participant_id)
            logger.info(
                f"👤 Set participant ID for Langfuse tracking: {participant_id}")

        ist_tz = ZoneInfo("Asia/Kolkata")
        current_hour = datetime.now(ist_tz).hour
        if 5 <= current_hour < 12:
            time_greeting = "morning"
        elif 12 <= current_hour < 17:
            time_greeting = "afternoon"
        else:
            time_greeting = "evening"

        await asyncio.sleep(1)
        await task.queue_frame(
            TTSSpeakFrame(
                f"Good {time_greeting}! Welcome to IHCL. I am Viraj, your personal holiday experience specialist. Whether you are dreaming of a palatial Taj escape, a vibrant Vivanta stay, or a soulful retreat with ama, I am here to help you find the perfect experience.  How may I assist you today?"
            )
        )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        # pass
        if langgraph_processor and hasattr(langgraph_processor, 'set_participant_id'):
            langgraph_processor.set_participant_id(client)
            logger.info(
                f"👤 Set participant ID for Langfuse tracking: {client}")

        ist_tz = ZoneInfo("Asia/Kolkata")
        current_hour = datetime.now(ist_tz).hour
        if 5 <= current_hour < 12:
            time_greeting = "morning"
        elif 12 <= current_hour < 17:
            time_greeting = "afternoon"
        else:
            time_greeting = "evening"

        await asyncio.sleep(1)
        await task.queue_frame(
            TTSSpeakFrame(
                f"Good {time_greeting}! Welcome to IHCL. I am Viraj, your personal holiday experience specialist. Whether you are dreaming of a palatial Taj escape, a vibrant Vivanta stay, or a soulful retreat with ama, I am here to help you find the perfect experience. How may I assist you today?"
            )
        )

    @transport.event_handler("on_data_received")
    async def on_data_received(transport, data, participant_id):
        # logger.info(f"Received data from participant {participant_id}: {data}")
        try:
            payload = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
            data_ = json_data = json.loads(payload)
        except Exception:
            logger.debug("Skipping non-JSON data packet on on_data_received")
            return

        if not isinstance(data_, dict):
            logger.debug("Skipping non-dict JSON packet on on_data_received")
            return

        # Handle RTVI send-text messages (type-based, not topic-based)
        msg_type = data_.get("type")
        if msg_type == "send-text":
            text = data_.get("data", {}).get("content", "").strip()
            if text:
                logger.info(f"Received RTVI send-text from {participant_id}: {text}")
                await task.queue_frames([
                    UserStartedSpeakingFrame(),
                    TranscriptionFrame(
                        text=text,
                        user_id=participant_id or "user",
                        timestamp=datetime.now().isoformat()
                    ),
                    UserStoppedSpeakingFrame()
                ])
            return
        elif msg_type in (
            "activity",
            "user-started-speaking",
            "user_started_speaking",
            "interrupt",
            "bot-interrupt",
            "client-interrupt",
        ):
            is_user_speaking = data_.get("is_user_speaking")
            if is_user_speaking is None:
                is_user_speaking = (data_.get("data") or {}).get("is_user_speaking", True)
            if is_user_speaking:
                logger.info(f"Received type-based interruption signal from {participant_id}")
                await task.queue_frames([
                    UserStartedSpeakingFrame(),
                    BotInterruptionFrame()
                ])
            return

        topic = data_.get("topic", None)

        # 'activity' topic is for user activity status (speaking or not)
        if topic == "activity":
            is_user_speaking = data_.get("is_user_speaking")
            if is_user_speaking is None:
                is_user_speaking = (data_.get("data") or {}).get("is_user_speaking", False)
            if is_user_speaking:
                logger.info(f"Received topic-based interruption signal from {participant_id}")
                await task.queue_frames([
                    UserStartedSpeakingFrame(),
                    BotInterruptionFrame()
                ])
            return
        elif topic == "rtvi":
            logger.debug(
                f"Received RTVI packet from {participant_id}: type={data_.get('type')} "
                f"event={data_.get('event')} action={data_.get('action')}"
            )
            if _extract_interrupt_signal(data_):
                logger.info(f"Received RTVI interruption signal from {participant_id}: type={data_.get('type')} event={data_.get('event')}")
                await task.queue_frames([
                    UserStartedSpeakingFrame(),
                    BotInterruptionFrame()
                ])
            return
        # 'language' topic is for changing TTS language settings
        elif topic == "language":
            language = data_.get("locale")
            logger.info(f"Language change requested: {language} (translation not enabled)")
            return
        # 'chat' topic is for user chat messages
        elif topic == "chat":
            try:
                # Parse the JSON data
                json_data = data_
                is_user_speaking = json_data.get("is_user_speaking", False)
                if is_user_speaking == True:
                    await task.queue_frames([
                        UserStartedSpeakingFrame(),
                        BotInterruptionFrame()
                    ])
                else:
                    # Create a TranscriptionFrame with the message
                    transcription_frame = TranscriptionFrame(
                        user_id=participant_id,
                        timestamp=json_data.get("timestamp"),
                        text=json_data.get("message", ""),
                        result=LiveResultResponse(
                            is_final=True,
                            speech_final=True,
                            channel=1,
                            metadata={}
                        )
                    )

                    # Queue the transcription frame to the task
                    await task.queue_frame(transcription_frame)

            except json.JSONDecodeError as e:
                # logger.error(f"Failed to parse JSON data: {e}")
                pass
            except Exception as e:
                pass
                # logger.error(f"Error processing data: {e}")
        else:
            pass
            # logger.warning(f"Unknown topic received: {topic}")

    @transport.event_handler("on_participant_disconnected")
    async def on_participant_disconnected(transport, participant_id):
        del participant_id  # Unused parameter
        # Clean up room-scoped hotel data from memory
        if room_name:
            from src.bot.tools.taj_data_loader import cleanup_room_data
            cleanup_room_data(room_name)
        await task.cancel()
