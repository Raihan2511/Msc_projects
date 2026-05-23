"""Pipeline configuration for the hotel booking bot."""

import json
import os
from loguru import logger
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.azure.stt import AzureSTTService
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.transcript_processor import TranscriptProcessor
from pipecat.processors.user_idle_processor import UserIdleProcessor
from ..infrastructure.events import handle_user_idle
import azure.cognitiveservices.speech as speechsdk
from config.config_loader import get_secrets

secrets = get_secrets()

class AzureSTTWithNoiseSuppression(AzureSTTService):
    """Azure STT Service with noise suppression enabled."""
    def __init__(self, api_key: str, region: str, **kwargs):
        super().__init__(api_key=api_key, region=region, **kwargs)

        # self._speech_config.set_property(
        #     speechsdk.PropertyId.AudioConfig_AudioProcessingOptions,
        #     # Enables Acoustic Echo Cancellation, Auto Gain Control, Noise Suppression
        #     '{"AEC":true,"AGC":true,"NS":true}'
        # )
        # For more aggressive noise suppression, replace the above with this:
        self._speech_config.set_property(
            speechsdk.PropertyId.AudioConfig_AudioProcessingOptions,
            '{"AEC":true,"AGC":true,"NS":true,"NsMode":"Aggressive"}'
        )

        # Alternative: simpler property if available
        self._speech_config.set_property(
            speechsdk.PropertyId.SpeechServiceConnection_InitialSilenceTimeoutMs,
            "5000"
        )

        # Enable dictation mode for better recognition of punctuation, numbers, and formatting
        self._speech_config.enable_dictation()

        # Set output format to detailed for richer recognition results
        self._speech_config.output_format = speechsdk.OutputFormat.Detailed

        # Enable profanity masking to raw (unmasked) for accurate transcription
        self._speech_config.set_profanity(speechsdk.ProfanityOption.Raw)

        logger.info("Azure STT initialized with noise suppression and dictation mode enabled")

def create_services(
    voice_id: str = None,
):
    """Create and configure AI services."""
    stt = AzureSTTWithNoiseSuppression(
        api_key=secrets.get("AZURE_SPEECH_API_KEY"),
        region=secrets.get("AZURE_SPEECH_REGION"),
        auto_detect_source_language_config = {
            "candidate_languages": [
                "en-IN",  # India
                "en-US",  # United States
                "en-GB",  # United Kingdom
                "en-SG",  # Singapore
                "en-AU",  # Australia
                "en-NZ",  # New Zealand
                "en-ZA",  # South Africa
                "en-CA",  # Canada
            ]
        }
    )
    tts = ElevenLabsTTSService(
        api_key=secrets.get("ELEVENLABS_API_KEY"),
        voice_id=voice_id,
        model="eleven_multilingual_v2",
        speed=secrets.get("ELEVENLABS_SPEED_EN"),
        stability=secrets.get("ELEVENLABS_STABILITY_EN"),
        similarity_boost=secrets.get("ELEVENLABS_SIMILARITY_BOOST_EN"),
        style=secrets.get("ELEVENLABS_STYLE_EN")
    )
    return stt, tts


def create_pipeline(transport, stt, tts, llm, transcript: TranscriptProcessor, room_name,source, rtvi):
    """Create the processing pipeline."""
    user_idle_processor = UserIdleProcessor(
        callback=handle_user_idle, timeout=60.0 * 5)

    return Pipeline([
        transport.input(),
        stt,
        rtvi,
        user_idle_processor,
        transcript.user(),
        llm,
        tts,
        transcript.assistant(),
        transport.output(),
    ])
