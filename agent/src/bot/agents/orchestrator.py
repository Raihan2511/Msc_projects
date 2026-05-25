"""Orchestrator Agent for the multi-agent hotel booking system."""

from datetime import datetime
import os
from typing import Optional
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI
from src.bot.models.vllm_chat import create_vllm_model as ChatOpenAI
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from loguru import logger
from config.orchestrator_prompt import get_orchestrator_persona_prompt, get_orchestrator_system_prompt
# from langchain_groq import ChatGroq
from langchain_anthropic import ChatAnthropic
# from config.welcome import welcome_system_prompt
from config.intent_prompt import get_intent_system_prompt

from src.bot.tools import (
    route_to_faq_agent, 
    route_to_search_agent,
    route_to_room_agent,
)

def format_orchestrator_prompt(mobile_number:str, request_date: Optional[datetime] = None,) -> str:
    """Format the orchestrator prompt with dynamic data."""
    intent_prompt = get_intent_system_prompt()
    persona_prompt = get_orchestrator_persona_prompt()
    system_prompt = get_orchestrator_system_prompt()
    prompt = intent_prompt + "\n" + persona_prompt + "\n" + system_prompt
    prompt = prompt.replace("<MOBILE_NUMBER>", mobile_number)
    if request_date:
        prompt = prompt.replace("<DATE>", request_date.strftime("%d %B %Y, %I:%M %p"))
        prompt = prompt.replace("<DAY>", request_date.strftime("%A"))
        prompt = prompt.replace("<YEAR>", request_date.strftime("%Y"))
    return prompt

def create_orchestrator_agent(mobile_number:str):
    """Create the orchestrator agent graph."""
    request_date = datetime.now()
    ORCHESTRATOR_PROMPT = format_orchestrator_prompt(mobile_number, request_date)
    # logging the prompt can expose sensitive information, so be cautious
    logger.debug(f"Orchestrator Prompt: {ORCHESTRATOR_PROMPT}")

    # Initialize the model
    logger.info("Initializing Orchestrator Model")
    # model = create_vllm_model(temperature=0)
    model= ChatOpenAI(
        model="qwen-tools",
        base_url=os.getenv("VLLM_BASE_URL"),
        api_key="not-needed",
        temperature=0,
        streaming=True,
    )
    logger.info(f"Orchestrator Model: {model}")
    # model = ChatGroq(
    #     api_key=os.getenv("GROQ_API_KEY"),
    #     model="meta-llama/llama-4-scout-17b-16e-instruct",
    # )
 
    # model = ChatAnthropic(
    #     api_key=os.getenv("ANTHROPIC_API_KEY"),
    #     model="claude-sonnet-4-6",
    #     temperature=0,
    # )

    # model = ChatOpenAI(
    #     api_key=os.getenv("ANTHROPIC_API_KEY"),
    #     model_name="claude-sonnet-4-5-20250929",
    #     base_url="https://api.anthropic.com/v1/",
    #     temperature=0,
    #     streaming=True,
    # )
    # from langchain_openai import ChatOpenAI
    
    # model = ChatOpenAI(
    #     api_key=os.getenv("GROQ_API_KEY"),
    #     model_name="qwen/qwen3-32b",
    #     base_url="https://api.groq.com/openai/v1",
    #     temperature=0.0,
    #     max_tokens=8192,
    #     streaming=True,
    # )

    # Bind tools to the model
    tools = [
        route_to_faq_agent,
        route_to_search_agent,
        route_to_room_agent,
    ]
    model_with_tools = model.bind_tools(tools)

    # Define the function that calls the model
    def call_orchestrator_model(state: MessagesState):
        messages = state['messages']

        # Add system message if not present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=ORCHESTRATOR_PROMPT)] + messages

        # Fix Azure OpenAI bug: truncate tool_call IDs to 40 chars
        from langchain_core.messages import AIMessage, ToolMessage
        fixed_messages = []
        for msg in messages:
            if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls:
                # Truncate tool call IDs
                fixed_tool_calls = []
                for tc in msg.tool_calls:
                    if isinstance(tc, dict):
                        tc_copy = tc.copy()
                        if 'id' in tc_copy and len(tc_copy['id']) > 40:
                            tc_copy['id'] = tc_copy['id'][:40]
                        fixed_tool_calls.append(tc_copy)
                    else:
                        fixed_tool_calls.append(tc)

                # Create new AIMessage with truncated tool call IDs
                new_msg = AIMessage(
                    content=msg.content,
                    additional_kwargs=msg.additional_kwargs,
                    tool_calls=fixed_tool_calls,
                    id=msg.id
                )
                fixed_messages.append(new_msg)
            elif isinstance(msg, ToolMessage) and hasattr(msg, 'tool_call_id') and len(msg.tool_call_id) > 40:
                # Truncate tool_call_id in ToolMessage
                new_msg = ToolMessage(
                    content=msg.content,
                    tool_call_id=msg.tool_call_id[:40],
                    additional_kwargs=msg.additional_kwargs,
                    name=msg.name if hasattr(msg, 'name') else None,
                    id=msg.id
                )
                fixed_messages.append(new_msg)
            else:
                fixed_messages.append(msg)

        # CRITICAL: Trim context to stay within 4096 token limit.
        # Keep SystemMessage + last 4 conversational messages only.
        # Strip all ToolMessages — they waste tokens and confuse routing.
        if len(fixed_messages) > 5:
            system_msg = fixed_messages[0] if isinstance(fixed_messages[0], SystemMessage) else None
            conversational = [
                m for m in fixed_messages[1:]
                if isinstance(m, (HumanMessage, SystemMessage))
                or (isinstance(m, AIMessage) and not getattr(m, 'tool_calls', None))
            ]
            trimmed = conversational[-4:]
            fixed_messages = ([system_msg] if system_msg else []) + trimmed
            logger.info(f"📏 Trimmed orchestrator messages to {len(fixed_messages)}")

        response = model_with_tools.invoke(fixed_messages)
        
        # ── Safety net: if the model responded with text instead of a tool call ──
        # The 7B model sometimes ignores routing instructions and generates a
        # free-text response. Detect this and force the correct route.
        if not (hasattr(response, 'tool_calls') and response.tool_calls):
            last_user_msg = ""
            for m in reversed(fixed_messages):
                if isinstance(m, HumanMessage):
                    last_user_msg = m.content.lower()
                    break

            import uuid
            from langchain_core.messages import AIMessage as _AI

            # ── 1. Room-agent triggers — user is selecting / showing interest in a specific hotel ──
            # Must be checked BEFORE search triggers because the same keywords overlap.
            ROOM_TRIGGERS = [
                "looks interesting", "looks good", "interested in",
                "tell me more", "more about", "i like", "i want",
                "book", "booking", "reserve", "reservation",
                "rooms at", "rooms in", "check rooms", "show rooms",
                "select", "choose", "pick", "go with",
            ]
            should_force_room = any(kw in last_user_msg for kw in ROOM_TRIGGERS)

            if should_force_room:
                logger.warning(
                    f"⚠️ Orchestrator hallucinated — force-routing to room_agent for: {last_user_msg[:60]}"
                )
                forced_tool_call = _AI(
                    content="",
                    tool_calls=[{
                        "name": "route_to_room_agent",
                        "args": {"query": last_user_msg, "context": ""},
                        "id": f"forced_{uuid.uuid4().hex[:16]}",
                        "type": "tool_call",
                    }]
                )
                return {"messages": [forced_tool_call]}

            # ── 2. Search triggers — user is looking for hotels ──
            SEARCH_TRIGGERS = [
                "hotel", "resort", "palace", "villa", "spa", "suites",
                "show me", "find", "search",
                "room", "goa", "delhi", "mumbai", "jaipur", "kolkata",
                "vivanta", "taj", "ginger", "seleqtions", "ama stays"
            ]
            should_force_search = any(kw in last_user_msg for kw in SEARCH_TRIGGERS)

            if should_force_search:
                logger.warning(
                    f"⚠️ Orchestrator hallucinated — force-routing to search_agent for: {last_user_msg[:60]}"
                )
                forced_tool_call = _AI(
                    content="",
                    tool_calls=[{
                        "name": "route_to_search_agent",
                        "args": {"query": last_user_msg, "context": ""},
                        "id": f"forced_{uuid.uuid4().hex[:16]}",
                        "type": "tool_call",
                    }]
                )
                return {"messages": [forced_tool_call]}

        # If the response contains routing tool calls, suppress the text content
        if hasattr(response, 'tool_calls') and response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call.get('name') in [
                    'route_to_faq_agent',
                    'route_to_search_agent',
                    'route_to_room_agent'
                ]:
                    # Suppress content for routing tools to avoid double acknowledgment
                    response.content = ""
                    break
        
        return {"messages": [response]}

    # Define the graph
    workflow = StateGraph(MessagesState)

    # Add nodes
    workflow.add_node("orchestrator", call_orchestrator_model)
    workflow.add_node("orchestrator_tools", ToolNode(tools))

    # Set entry point
    workflow.set_entry_point("orchestrator")

    # Define conditional edges
    def should_use_orchestrator_tools(state: MessagesState):
        messages = state['messages']
        last_message = messages[-1]
        if last_message.tool_calls:
            return "orchestrator_tools"
        return "__end__"
    
    def after_tools(state: MessagesState):
        """Determine what to do after tool execution."""
        messages = state['messages']
        # Check if the last message is a ToolMessage from a routing tool
        if messages:
            last_message = messages[-1]
            if hasattr(last_message, 'name'):
                # If the last tool was a routing tool, end immediately (don't go back to orchestrator)
                if last_message.name in [
                    "route_to_faq_agent",
                    "route_to_search_agent",
                    "route_to_room_agent"
                ]:
                    return "__end__"
        
        # For non-routing tools, continue with orchestrator
        return "orchestrator"

    workflow.add_conditional_edges(
        "orchestrator",
        should_use_orchestrator_tools,
    )

    # Add conditional edge from tools - either end or back to orchestrator
    workflow.add_conditional_edges(
        "orchestrator_tools",
        after_tools,
        {
            "orchestrator": "orchestrator",
            "__end__": "__end__"
        }
    )

    # Compile the graph
    return workflow.compile()


__all__ = ["create_orchestrator_agent"]
