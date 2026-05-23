"""
src/bot/models/vllm_chat.py
────────────────────────────────────────────────────────────────────────────
Drop-in replacement for AzureChatOpenAI / ChatOpenAI in all LangGraph agents.

WHY THIS EXISTS
──────────────
LangGraph's tool-call routing checks `last_message.tool_calls` on the AIMessage
object. Standard OpenAI-hosted models populate this field automatically because
the API returns structured tool_calls in the response JSON.

Our fine-tuned model was trained to output raw text JSON:
    '{"tool_calls": [{"name": "get_weather", "arguments": {"location": "Delhi"}}]}'

vLLM serves this as plain string content — `message.tool_calls` stays empty.
LangGraph's `should_continue` sees no tool calls → routes to __end__ → tools
never fire → agents are broken.

THE FIX
───────
This wrapper:
  1. Calls the vLLM server via ChatOpenAI (OpenAI-compatible endpoint)
  2. Intercepts every AIMessage response
  3. If content is JSON with a "tool_calls" key:
       → Parses the calls
       → Builds proper ToolCall objects
       → Returns AIMessage with tool_calls populated + content cleared
  4. If content is plain text (conversational response):
       → Returns AIMessage unchanged

USAGE IN AGENTS
───────────────
Replace this in faq.py / orchestrator.py / room.py / search.py:

    from langchain_openai import AzureChatOpenAI
    model = AzureChatOpenAI(...)

With this:

    from src.bot.models.vllm_chat import create_vllm_model
    model = create_vllm_model()

Everything else in the agent files stays identical.
bind_tools(), ToolNode, StateGraph — all unchanged.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Iterator, List, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

VLLM_BASE_URL  = os.getenv("VLLM_BASE_URL",   "http://localhost:8000/v1")
VLLM_MODEL     = os.getenv("VLLM_MODEL_NAME",  "qwen-tools")


# ─────────────────────────────────────────────────────────────────────────────
# Output parser — converts raw JSON content → structured tool_calls
# ─────────────────────────────────────────────────────────────────────────────

def _extract_first_json_object(text: str) -> str | None:
    """Extract the first balanced JSON object from text."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape_next = False
    for i in range(start, len(text)):
        c = text[i]
        if escape_next:
            escape_next = False
            continue
        if c == '\\' and in_string:
            escape_next = True
            continue
        if c == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return text[start:i+1]
    return None

def _parse_tool_calls(content: str) -> tuple[list[dict], str]:
    """
    Try to extract tool calls from raw model output using balanced brace extraction.
    """
    text = content.strip()
    if not text:
        return [], ""

    # Strip Qwen/ChatML tokens that might leak into the response
    for token in ["<|im_start|>", "<|im_end|>", "assistant", "\n"]:
        if text.startswith(token):
            text = text[len(token):].strip()
        if token in text:
            pass
    
    text = text.replace("<|im_start|>", "").replace("<|im_end|>", "").replace("assistant", "", 1).strip()

    if text.startswith("```"):
        lines = text.split("\n")
        text  = "\n".join(
            l for l in lines if not l.strip().startswith("```")
        ).strip()

    json_str = _extract_first_json_object(text)
    parsed = None
    if json_str:
        try:
            parsed = json.loads(json_str)
        except (json.JSONDecodeError, ValueError):
            pass

    if parsed is None or not isinstance(parsed, dict):
        # Not JSON at all — plain conversational response
        return [], content

    raw_calls = parsed.get("tool_calls")
    if raw_calls is None:
        # JSON but no tool_calls key — treat as plain text
        return [], content

    if not isinstance(raw_calls, list) or len(raw_calls) == 0:
        # tool_calls present but empty — model correctly declined to call
        # Return empty content (no text response either — the model is in
        # "I have no tool to call" mode, let the agent handle gracefully)
        return [], ""

    # Build LangChain-compatible tool_call dicts
    tool_calls = []
    for call in raw_calls:
        if not isinstance(call, dict):
            continue
        name = call.get("name", "")
        args = call.get("arguments", {})
        if not name:
            continue
        if not isinstance(args, dict):
            # Model sometimes serialises args as a JSON string
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, ValueError):
                    args = {}
            else:
                args = {}

        tool_calls.append({
            "name":  name,
            "args":  args,
            "id":    f"call_{uuid.uuid4().hex[:24]}",  # LangChain expects an id
            "type":  "tool_call",
        })

    return tool_calls, ""


# ─────────────────────────────────────────────────────────────────────────────
# Custom chat model
# ─────────────────────────────────────────────────────────────────────────────

class VLLMChatModel(BaseChatModel):
    """
    LangChain BaseChatModel wrapper around a vLLM OpenAI-compatible endpoint.

    Internally uses ChatOpenAI to make the API call, then post-processes
    the response to promote raw JSON tool_calls from content into the
    structured AIMessage.tool_calls field that LangGraph relies on.

    Attributes:
        base_url:    vLLM server URL (default: http://localhost:8000/v1)
        model_name:  served model name (default: qwen-tools)
        temperature: generation temperature
        streaming:   enable streaming (passthrough to ChatOpenAI)
        _bound_tools: tools schema injected via bind_tools(), forwarded to vLLM
    """

    base_url:    str   = VLLM_BASE_URL
    model_name:  str   = VLLM_MODEL
    temperature: float = 0.0
    streaming:   bool  = False

    # Internal: populated by bind_tools()
    _bound_tools: list[dict] = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._bound_tools = []

    # ── Pydantic config ───────────────────────────────────────────────────────
    class Config:
        arbitrary_types_allowed = True

    # ── Required by BaseChatModel ─────────────────────────────────────────────
    @property
    def _llm_type(self) -> str:
        return "vllm-custom"

    # ── build the underlying ChatOpenAI client ────────────────────────────────
    def _get_client(self) -> ChatOpenAI:
        return ChatOpenAI(
            base_url   = self.base_url,
            api_key    = "not-needed",          # vLLM doesn't check API keys
            model_name = self.model_name,
            temperature= self.temperature,
            streaming  = self.streaming,
        )

    # ── bind_tools: store schema, forward to vLLM via ChatOpenAI ─────────────
    def bind_tools(
        self,
        tools: Sequence[Any],
        **kwargs,
    ) -> "VLLMChatModel":
        """
        Accept LangChain tool objects, convert to OpenAI tool schema dicts,
        store them so _generate() can forward them to vLLM.

        vLLM + our Jinja template will inject these schemas into the
        [BEGIN OF AVAILABLE TOOLS] block automatically.
        """
        from langchain_core.utils.function_calling import convert_to_openai_tool

        tool_schemas = []
        for tool in tools:
            if isinstance(tool, dict):
                tool_schemas.append(tool)
            else:
                tool_schemas.append(convert_to_openai_tool(tool))

        # Return a copy with tools stored
        clone = self.copy()
        clone._bound_tools = tool_schemas

        # Also pass tool_choice if requested (e.g. tool_choice="required")
        if "tool_choice" in kwargs:
            clone._tool_choice = kwargs["tool_choice"]
        return clone

    # ── core generation ───────────────────────────────────────────────────────
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> ChatResult:
        """
        1. Build ChatOpenAI client
        2. Forward messages + tool schemas to vLLM
        3. Receive raw response
        4. Post-process: promote JSON tool_calls from content → AIMessage.tool_calls
        5. Return ChatResult
        """
        client = self._get_client()

        # Forward bound tools to vLLM so the Jinja template injects schemas
        invoke_kwargs: dict[str, Any] = {}
        if self._bound_tools:
            invoke_kwargs["tools"] = self._bound_tools
        if hasattr(self, "_tool_choice"):
            invoke_kwargs["tool_choice"] = self._tool_choice

        # Call vLLM
        raw_response: AIMessage = client.invoke(
            messages,
            stop=stop,
            **invoke_kwargs,
        )

        # ── Post-process ──────────────────────────────────────────────────────
        # Check if vLLM already parsed structured tool_calls (unlikely with
        # custom format, but handle gracefully if it does)
        if raw_response.tool_calls:
            # vLLM already parsed structured tool calls — use as-is
            return ChatResult(generations=[
                ChatGeneration(message=raw_response)
            ])

        # vLLM returned plain string content — try to extract tool calls
        content        = raw_response.content or ""
        tool_calls, remaining_content = _parse_tool_calls(content)

        if tool_calls:
            # Build proper AIMessage with structured tool_calls
            message = AIMessage(
                content    = remaining_content,
                tool_calls = tool_calls,
            )
        else:
            # Plain conversational response — pass through unchanged
            message = AIMessage(content=remaining_content or content)

        return ChatResult(generations=[ChatGeneration(message=message)])


def create_vllm_model(
    base_url:   str   = VLLM_BASE_URL,
    model: str   = VLLM_MODEL,
    temperature:float = 0.0,
    streaming:  bool  = False,
    **kwargs: Any
) -> VLLMChatModel:
    """
    Create a VLLMChatModel instance. Acts as a drop-in replacement for ChatOpenAI.
    """
    # map model if model_name was strangely passed
    model_name = kwargs.get("model_name", model)
    return VLLMChatModel(
        base_url   = base_url,
        model_name = model_name,
        temperature= temperature,
        streaming  = streaming,
    )
