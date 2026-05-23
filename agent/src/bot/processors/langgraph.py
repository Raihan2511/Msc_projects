"""Pipecat integration for voice processing with the multi-agent system."""

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Union
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langgraph.checkpoint.memory import MemorySaver
from loguru import logger

from pipecat.frames.frames import (
    DataFrame,
    Frame,
    TextFrame,
    TranscriptionFrame,
    InterimTranscriptionFrame,
    BotInterruptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    # Fun
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


try:
    from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
    from langfuse import propagate_attributes
    from src.services.langfuse_service import get_langfuse
    get_langfuse()
    langfuse_handler = LangfuseCallbackHandler()
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False
    langfuse_handler = None
    propagate_attributes = None

try:
    from langchain_core.messages import AIMessageChunk
except ImportError:
    AIMessageChunk = None


@dataclass
class ToolResultMessage(DataFrame):
    """Custom frame for tool results in Pipecat pipeline."""
    result: Any
    type: str = "tool_result"

    def __str__(self):
        return f"{self.name}(result: {self.result})"


class UnifiedLanggraphProcessor(FrameProcessor):
    """
    Unified LangGraph processor for Pipecat that integrates with the multi-agent system.

    This processor handles voice transcriptions and routes them through the multi-agent
    system, streaming responses back through the Pipecat pipeline.
    """

    def __init__(
        self,
        graph: Any,
        *,
        init_state: dict[str, str] | None = None,
        checkpointer: MemorySaver | None = None,
    ):
        super().__init__()
        self._checkpointer = checkpointer or MemorySaver()

        self._graph = graph

        self._participant_id: str | None = None
        self._init_state = init_state or {}
        self._callbacks: list[BaseCallbackHandler] = []

        # Buffer to accumulate and filter bracket patterns like [0, 6]
        self._bracket_buffer = ""
        self._in_bracket = False

        self._json_buffer = ""
        self._json_depth = 0

        if LANGFUSE_AVAILABLE and langfuse_handler:
            self._callbacks.append(langfuse_handler)

    def set_participant_id(self, participant_id: str):
        """Set the participant ID for checkpointer thread management."""
        self._participant_id = participant_id
        logger.info(
            f"🎯 New participant {participant_id} - using checkpointer for conversation state")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames, particularly transcription frames from STT."""
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            logger.debug(f"🎤 Got transcription frame: {frame.text}")
            if frame.text and not isinstance(frame, InterimTranscriptionFrame):
                await self._ainvoke(frame.text.strip())
        else:
            await self.push_frame(frame, direction)

    @staticmethod
    def _clean_alignment_metadata(content: str) -> str:
        """Remove word alignment metadata and leaked ChatML tags from content."""
        # Strip ChatML and system tags that sometimes leak
        clean = content.replace("<|im_start|>", "").replace("<|im_end|>", "").replace("assistant", "")
        # Pattern matches [number, number] which is room selection indices
        return re.sub(r'\[\d+,\s*\d+\]', '', clean)

    def _filter_bracket_pattern(self, chunk: str) -> str:
        """
        Filter out [number, number] patterns that may come character by character.
        Returns the text that should be output (may be empty if buffering).
        """
        output = ""

        for char in chunk:
            if char == '[' and not self._in_bracket:
                # Start potential bracket pattern
                self._in_bracket = True
                self._bracket_buffer = '['
            elif self._in_bracket:
                self._bracket_buffer += char

                # Check if we have a complete pattern like [0, 6]
                if char == ']':
                    # Check if buffer matches [number, number] pattern
                    if re.match(r'\[\d+,\s*\d+\]', self._bracket_buffer):
                        # If it matches, we discard the entire buffer and reset
                        self._in_bracket = False
                        self._bracket_buffer = ""
                    else:
                        # Not a pattern we care about, flush buffer to output
                        output += self._bracket_buffer
                        self._in_bracket = False
                        self._bracket_buffer = ""
            else:
                output += char

        return output

    def _filter_json_from_stream(self, chunk: str) -> str:
        """Stateful buffer that catches and eats JSON objects character by character."""
        output = ""
        for char in chunk:
            if char == '{' and self._json_depth == 0:
                self._json_depth = 1
                self._json_buffer = "{"
            elif self._json_depth > 0:
                self._json_buffer += char
                if char == '{': self._json_depth += 1
                elif char == '}': 
                    self._json_depth -= 1
                    if self._json_depth == 0:
                        # Complete JSON object — discard it permanently
                        self._json_buffer = ""
            else:
                output += char
        return output

    def __get_token_value(self, text: Union[str, Any]) -> str:
        """Extract text value from different chunk types."""
        if isinstance(text, ToolMessage):
            return ""
        if isinstance(text, AIMessage):
            content = text.content
            if isinstance(content, list):
                parts = []
                for c in content:
                    if isinstance(c, dict) and "text" in c:
                        parts.append(str(c["text"]))
                    else:
                        parts.append(str(c))
                joined = "".join(parts)
                return UnifiedLanggraphProcessor._clean_alignment_metadata(joined)
            if isinstance(content, str):
                return UnifiedLanggraphProcessor._clean_alignment_metadata(content)
            result = str(content)
            return UnifiedLanggraphProcessor._clean_alignment_metadata(result)
        if AIMessageChunk and isinstance(text, AIMessageChunk):
            content = str(text.content)
            return UnifiedLanggraphProcessor._clean_alignment_metadata(content)
        elif isinstance(text, str):
            return UnifiedLanggraphProcessor._clean_alignment_metadata(text)
        else:
            result = str(text) if text else ""
            if UnifiedLanggraphProcessor._is_tool_call_json(result):
                return ""
            return UnifiedLanggraphProcessor._clean_alignment_metadata(result)

    async def _ainvoke(self, text: str):
        """Invoke the multi-agent system with user input and stream response."""
        logger.info(f"🤖 Invoking unified multi-agent system with: {text}")
        await self.push_frame(LLMFullResponseStartFrame())

        # Reset bracket and json filter state for new invocation
        self._bracket_buffer = ""
        self._in_bracket = False
        self._json_buffer = ""
        self._json_depth = 0

        try:
            input_state = {
                "messages": [HumanMessage(content=text)],
                **self._init_state,
            }

            config = {
                "configurable": {"thread_id": self._participant_id},
                "callbacks": self._callbacks,
            }

            response_content = ""

            # Wrap the graph invocation with Langfuse user tracking
            async def process_with_user_tracking():
                nonlocal response_content
                async for event in self._graph.astream_events(
                    input_state,
                    config=config,
                    version="v1",
                ):
                    match event["event"]:
                        case "on_chat_model_stream":
                            chunk = event["data"]["chunk"]
                            if hasattr(chunk, 'tool_call_chunks') and chunk.tool_call_chunks:
                                continue
                            chunk_text = self.__get_token_value(chunk)
                            if chunk_text:
                                # Filter out [number, number] patterns character by character
                                filtered_text = self._filter_bracket_pattern(chunk_text)
                                if filtered_text:
                                    # Next, filter out JSON chunks character by character
                                    final_text = self._filter_json_from_stream(filtered_text)
                                    if final_text:
                                        response_content += final_text
                                        await self.push_frame(TextFrame(final_text))
                        case "on_tool_start":
                            logger.info(
                                f"🔧 Starting tool: {event['name']} with inputs: {event['data'].get('input')}")
                        case "on_tool_end":
                            tool_name = event.get("name")
                            allowed_tools_to_speak = [
                                "get_room_availability_room",
                                "get_offers_rooms_with_room_id"
                            ]
                            if tool_name in allowed_tools_to_speak:
                                content = event['data'].get("output")
                                content = content.content
                                # Clean any alignment metadata from tool output
                                cleaned_content = self._clean_alignment_metadata(str(content))
                                await asyncio.sleep(2)
                                await self.push_frame(
                                    TextFrame(cleaned_content)
                                )
                            logger.info(
                                f"🔧 Tool completed: {event.get('name', 'unknown')} with output: {event['data'].get('output')}")
                        case "on_retriever_end":
                            docs: list[Document] = event["data"]["output"]["documents"]
                            logger.info(f"📚 Sending {len(docs)} docs")
                            for doc in docs:
                                await self.push_frame(
                                    ToolResultMessage(
                                        doc.model_dump(exclude_none=True))
                                )
                        case _:
                            pass

            # Langfuse user tracking disabled — uncomment to re-enable
            await process_with_user_tracking()

            if response_content:
                logger.debug(f"💾 Response processed with checkpointer thread: {self._participant_id}")
                
            try:
                final_state = self._graph.get_state(config)
                if final_state and final_state.values.get("messages"):
                    last_msg = final_state.values["messages"][-1]
                    if isinstance(last_msg, AIMessage) and last_msg.content and not getattr(last_msg, "tool_calls", None):
                        content = last_msg.content
                        # If string starts with "Okay cool," and is longer than what the LLM already leaked
                        if content.startswith("Okay cool, ") and len(content) > len(response_content):
                            # The LLM leaked the first few tokens and then hit the tool call.
                            rc = response_content.strip()
                            if content.startswith(rc):
                                # Just push the remaining unseen chunk so we don't repeat the intro
                                missing_part = content[len(rc):]
                                if missing_part:
                                    logger.info(f"🗣️ Pushing missing template text to TTS: {missing_part[:40]}...")
                                    await self.push_frame(TextFrame(missing_part))
                            else:
                                # Safe fallback if LLM hallucinates randomly
                                logger.info(f"🗣️ Pushing full template to TTS fallback: {content[:40]}...")
                                await self.push_frame(TextFrame(content))
            except Exception as e:
                logger.warning(f"⚠️ Failed to pull manual template from final state: {e}")

        except GeneratorExit:
            logger.exception(f"⚠️ {self} generator was closed prematurely")
        except Exception as e:
            logger.exception(f"❌ {self} an unknown error occurred: {e}")

        await self.push_frame(LLMFullResponseEndFrame())


__all__ = [
    "UnifiedLanggraphProcessor",
    "ToolResultMessage"
]

