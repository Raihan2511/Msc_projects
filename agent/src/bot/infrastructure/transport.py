"""Transport configuration for LiveKit."""

import os
from fastapi import WebSocket
from pipecat.transports.services.livekit import LiveKitTransport, LiveKitParams
from pipecat.runner.livekit import generate_token_with_agent
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from config.settings import PARTICIPANT_NAME
from loguru import logger

from config.config_loader import get_secrets

secrets = get_secrets()


async def safe_on_data_received(self, data, participant_id=None):
    """_async_on_data_received that handles None participant."""
    try:
        if participant_id is None:
            if hasattr(data, "participant") and data.participant:
                participant_id = data.participant.sid
            else:
                participant_id = "unknown_user"

        payload_to_forward = None
        try:
            import json

            packet_topic = getattr(data, "topic", None)
            data_content = data.data if hasattr(data, "data") else data
            json_data = json.loads(data_content)

            message_text = json_data.get("message", json_data.get("text", "")).strip()

            # Also check for RTVI send-text format (text at data.content)
            if not message_text and json_data.get("type") == "send-text":
                message_text = json_data.get("data", {}).get("content", "").strip()

            # Preserve LiveKit packet topic if frontend sets topic at transport level
            # instead of embedding it inside JSON.
            if packet_topic and "topic" not in json_data:
                json_data["topic"] = packet_topic

            topic = json_data.get("topic") or packet_topic
            msg_type = json_data.get("type")
            control_types = {
                "send-text",
                "activity",
                "user-started-speaking",
                "user-stopped-speaking",
                "user_started_speaking",
                "user_stopped_speaking",
                "interrupt",
                "bot-interrupt",
                "client-interrupt",
            }
            is_control_packet = (
                topic in {"activity", "language", "chat", "rtvi"}
                or msg_type in control_types
            )

            # Do not drop control packets (RTVI activity/interruption events).
            if not message_text and not is_control_packet:
                logger.debug(f"Transport: Skipping empty message from {participant_id}")
                return

            raw = data.data if hasattr(data, "data") else data

            if isinstance(raw, bytes):
                payload_to_forward = raw
            else:
                payload_to_forward = str(raw).encode("utf-8")

        except Exception as parse_error:
            logger.debug(
                f"Transport: Could not parse data for filtering: {parse_error}"
            )
            payload_to_forward = data.data if hasattr(data, "data") else data

        if hasattr(self, "_callbacks") and hasattr(self._callbacks, "on_data_received"):
            await self._callbacks.on_data_received(payload_to_forward, participant_id)
    except Exception as e:
        logger.error(f"Error in safe transport client: {e}")
        try:
            if hasattr(self, "_callbacks") and hasattr(
                self._callbacks, "on_data_received"
            ):
                fallback_payload = data.data if hasattr(data, "data") else data
                await self._callbacks.on_data_received(
                    fallback_payload, "fallback_user"
                )
        except Exception as e2:
            logger.error(f"Fallback transport client also failed: {e2}")


try:
    from pipecat.transports.livekit.transport import LiveKitTransportClient

    LiveKitTransportClient._async_on_data_received = safe_on_data_received
    logger.info("✅ Applied patch for LiveKit transport client")
except Exception as e:
    logger.warning(f"Could not apply patch: {e}")


class SafeLiveKitTransport(LiveKitTransport):
    """LiveKit transport with safe data handling."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.info("✅ SafeLiveKitTransport initialized with patch protection")


def _get_env_float(name: str, default: float) -> float:
    """Read float env var with fallback."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning(f"Invalid {name}={raw}, using default {default}")
        return default


def _build_vad_analyzer() -> SileroVADAnalyzer:
    """Create Silero VAD analyzer with env-configurable thresholds."""
    confidence = _get_env_float("VAD_CONFIDENCE", 0.7)
    start_secs = _get_env_float("VAD_START_SECS", 0.2)
    stop_secs = _get_env_float("VAD_STOP_SECS", 1.0)
    min_volume = _get_env_float("VAD_MIN_VOLUME", 0.6)

    logger.info(
        f"VAD params | confidence={confidence} start_secs={start_secs} "
        f"stop_secs={stop_secs} min_volume={min_volume}"
    )

    return SileroVADAnalyzer(
        params=VADParams(
            confidence=confidence,
            start_secs=start_secs,
            stop_secs=stop_secs,
            min_volume=min_volume,
        )
    )


def _build_turn_analyzer():
    """Create smart turn analyzer when available."""
    try:
        from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (
            LocalSmartTurnAnalyzerV3,
        )

        logger.info("Turn analyzer enabled: LocalSmartTurnAnalyzerV3")
        return LocalSmartTurnAnalyzerV3()
    except Exception as e:
        logger.warning(f"Turn analyzer unavailable, continuing with VAD only: {e}")
        return None


def _create_livekit_params() -> LiveKitParams:
    """Create LiveKit params with optional turn analyzer support."""
    base_kwargs = dict(
        audio_in_filter=None,
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=_build_vad_analyzer(),
    )

    turn_analyzer = _build_turn_analyzer()
    if turn_analyzer is not None:
        try:
            return LiveKitParams(
                **base_kwargs,
                turn_analyzer=turn_analyzer,
            )
        except TypeError:
            logger.warning(
                "LiveKitParams doesn't support turn_analyzer in this pipecat version; "
                "falling back to VAD-only params"
            )

    return LiveKitParams(**base_kwargs)


def create_transport(
    session_name: str, source: str, websocket: WebSocket = None, stream_sid: str = None
):
    """Create and configure LiveKit transport for loan broker."""
    if source == "call":
        logger.info(f"☎️ Creating Twilio transport | session={session_name}")

        class DebugTwilioFrameSerializer(TwilioFrameSerializer):
            """Custom Twilio serializer with debug logging."""

            def serialize_frame(self, frame):
                if hasattr(frame, "data"):
                    logger.debug(f"🔊 Sending {len(frame.data)} bytes → Twilio")
                return super().serialize_frame(frame)

        serializer = DebugTwilioFrameSerializer(
            stream_sid or "dummy-stream",
            call_sid="dummy-call",
            account_sid="dummy-account",
            auth_token=os.getenv("TWILIO_AUTH_TOKEN", "dummy-token"),
        )

        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_sample_rate=8000,  # Twilio strict requirement
            audio_out_encoding="mulaw",  # Twilio strict requirement
            add_wav_header=False,  # Twilio expects raw μ-law
            vad_analyzer=_build_vad_analyzer(),
            serializer=serializer,
        )

        transport = FastAPIWebsocketTransport(websocket=websocket, params=params)

        logger.info("✅ Twilio WebSocket transport ready")
        return transport

    else:
        logger.info(f"💻 Creating LiveKit transport | session={session_name}")
        return SafeLiveKitTransport(
            url=secrets.get("LIVEKIT_URL"),
            token=generate_token_with_agent(
                api_key=secrets.get("LIVEKIT_API_KEY"),
                api_secret=secrets.get("LIVEKIT_API_SECRET"),
                participant_name=PARTICIPANT_NAME,
                room_name=session_name,
            ),
            room_name=session_name,
            params=_create_livekit_params(),
        )
