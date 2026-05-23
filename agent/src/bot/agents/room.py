"""Room Agent for browsing rooms at a selected hotel."""

import os
from langchain_core.messages import SystemMessage, ToolMessage, AIMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import AzureChatOpenAI
from src.bot.models.vllm_chat import create_vllm_model as ChatOpenAI

from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from config.room_prompt import format_room_prompt
from src.bot.tools.search_tools import create_room_tools
from src.bot.tools.communication import handoff_to_orchestrator, handoff_to_search_agent
from loguru import logger


def create_room_agent(room_id: str):
    model = ChatOpenAI(
        model="qwen-tools",
        base_url="https://noncharitable-nonsubmerged-aletha.ngrok-free.dev/v1/",
        api_key="not-needed",
        temperature=0,
        streaming=True,
        max_tokens=200,
    )

    _, get_hotel_rooms = create_room_tools(room_id, livekit_room_name=room_id)

    tools = [get_hotel_rooms, handoff_to_orchestrator, handoff_to_search_agent]

    model_fetch = model.bind_tools(
        tools,
        tool_choice={"type": "function", "function": {"name": "get_hotel_rooms"}}
    )
    model_auto = model.bind_tools(tools)

    ROOM_RESULTS_RESPONSE = (
        "Cool, here are the available rooms I found for this hotel. "
        "The details are on your screen. Which room catches your interest?"
    )

    def _rooms_fetched_in_session(messages: list) -> bool:
        """Check if get_hotel_rooms was already called anywhere in the session."""
        for m in messages:
            if isinstance(m, ToolMessage):
                name = getattr(m, "name", "") or ""
                if "get_hotel_rooms" in name:
                    return True
                content = getattr(m, "content", "") or ""
                if "room types)" in content.lower():
                    return True
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    if tc.get("name", "") == "get_hotel_rooms":
                        return True
        return False

    def call_room_model(state: MessagesState):
        raw_messages = state["messages"]

        routing_tools = {"route_to_search_agent", "route_to_room_agent", "route_to_faq_agent"}
        messages = []
        for msg in raw_messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                if any(tc.get("name") in routing_tools for tc in msg.tool_calls):
                    continue
            if isinstance(msg, ToolMessage) and getattr(msg, "name", "") in routing_tools:
                continue
            messages.append(msg)

        room_prompt = format_room_prompt()
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=room_prompt)] + messages

        rooms_already_fetched = _rooms_fetched_in_session(raw_messages)

        if len(messages) > 7:
            messages = [messages[0]] + messages[-6:]

        if rooms_already_fetched:
            logger.info("🏨 Rooms already fetched — using model_auto")
            active_model = model_auto
        else:
            # First time — force get_hotel_rooms if we know the hotel_id
            hotel_id_to_fetch = None
            
            # Check 1: Did we just come from a search handoff?
            for msg in reversed(raw_messages):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tc in msg.tool_calls:
                        if tc.get("name") == "handoff_to_room_agent":
                            hotel_id_to_fetch = tc.get("args", {}).get("hotel_id")
                            break
                if hotel_id_to_fetch:
                    break
            
            # Check 2: Did we come from an orchestrator handoff? (Injected into human msg)
            if not hotel_id_to_fetch:
                last_human = next(
                    (m for m in reversed(messages) if hasattr(m, "type") and m.type == "human"),
                    None
                )
                if last_human and "Hotel ID:" in getattr(last_human, "content", ""):
                    # e.g., "Hotel ID: 12345\n..."
                    content = last_human.content
                    try:
                        hotel_id_to_fetch = content.split("Hotel ID:")[1].split()[0].strip()
                    except:
                        pass

            if hotel_id_to_fetch:
                logger.info(f"🏨 Forcing get_hotel_rooms for hotel_id: {hotel_id_to_fetch[:8]}")
                # Re-bind to force it dynamically with the exact ID we found, just to be safe
                active_model = model.bind_tools(
                    tools,
                    tool_choice={"type": "function", "function": {"name": "get_hotel_rooms"}}
                )
            else:
                logger.warning("🏨 No rooms fetched and no hotel_id found in context! Using model_auto.")
                active_model = model_auto

        response = active_model.invoke(messages)
        return {"messages": [response]}

    # ── Post-rooms handler: inject hardcoded response after get_hotel_rooms ──

    def post_rooms_handler(state: MessagesState):
        """Called after get_hotel_rooms returns. Generates a template-based summary."""
        messages = state["messages"]

        # Find the get_hotel_rooms tool result
        room_result = None
        for msg in reversed(messages[-5:]):
            if isinstance(msg, ToolMessage) and (
                "get_hotel_rooms" in (getattr(msg, "name", "") or "")
                or "room types)" in (getattr(msg, "content", "") or "").lower()
            ):
                room_result = msg
                break

        if not room_result:
            logger.warning("📋 post_rooms: no room result found — using fallback")
            return {"messages": [AIMessage(content=ROOM_RESULTS_RESPONSE)]}

        # Extract hotel name and room names from the tool output
        content = room_result.content
        hotel_name = ""
        room_names = []

        for line in content.split("\n"):
            line = line.strip()
            # Parse header: "Rooms at Taj Exotica (6 room types):"
            if line.startswith("Rooms at ") and "room types)" in line:
                hotel_name = line.split("Rooms at ", 1)[1].split(" (")[0].strip()
            # Parse room lines: "1. Luxury Sea View | King | 24 sq m | Capacity: 3"
            elif line and line[0].isdigit() and ". " in line:
                name = line.split(". ", 1)[1].split(" | ")[0].strip()
                room_names.append({"name": name, "desc": ""})
            elif line.startswith("Desc: ") or line.startswith("desc: "):
                if room_names:
                    room_names[-1]["desc"] = line.split("esc: ", 1)[1].strip()

        count = len(room_names)
        hotel_part = f" at {hotel_name}" if hotel_name else ""
        INTRO = "Okay cool, I pulled up some rooms for you! "
        
        def fmt_room(r):
            name, desc = r["name"], r["desc"]
            return f"the {name} ({desc})" if desc else f"the {name}"

        if count >= 3:
            summary = (
                f"{INTRO}I found {count} room types{hotel_part}. "
                f"Including {fmt_room(room_names[0])}, and {fmt_room(room_names[1])}. "
                f"Which room catches your interest?"
            )
        elif count == 2:
            summary = (
                f"{INTRO}I found {count} room types{hotel_part} — "
                f"{fmt_room(room_names[0])} and {fmt_room(room_names[1])}. Which one catches your interest?"
            )
        elif count == 1:
            summary = f"{INTRO}I found one room type{hotel_part}: {fmt_room(room_names[0])}. Would you like to know more about it?"
        else:
            summary = f"I couldn't find any rooms{hotel_part}. Could you try a different hotel?"

        logger.info(f"📋 Rooms — template response with {count} rooms")
        return {"messages": [AIMessage(content=summary)]}

    # ── Build the graph ──

    workflow = StateGraph(MessagesState)
    workflow.add_node("room_agent", call_room_model)
    workflow.add_node("room_tools", ToolNode(tools))
    workflow.add_node("post_rooms", post_rooms_handler)
    workflow.set_entry_point("room_agent")

    def should_continue(state: MessagesState):
        messages = state["messages"]
        last_message = messages[-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "room_tools"
        return "__end__"

    workflow.add_conditional_edges("room_agent", should_continue)

    def after_tools(state: MessagesState):
        messages = state["messages"]

        for msg in reversed(messages[-3:]):
            if not isinstance(msg, ToolMessage):
                continue
            tool_name = getattr(msg, "name", "") or ""

            # Handoff tools → always end
            if tool_name in ("handoff_to_orchestrator", "handoff_to_search_agent"):
                return "__end__"

            # get_hotel_rooms → go to post_rooms for hardcoded response
            if "get_hotel_rooms" in tool_name:
                # Check for loops
                room_fetch_count = sum(
                    1 for m in messages
                    if isinstance(m, ToolMessage) and (
                        "get_hotel_rooms" in (getattr(m, "name", "") or "")
                        or "room types)" in (getattr(m, "content", "") or "").lower()
                    )
                )
                if room_fetch_count > 1:
                    logger.warning(f"🔁 Loop detected: get_hotel_rooms called {room_fetch_count}x — forcing end")
                    return "__end__"
                return "post_rooms"

        return "room_agent"

    workflow.add_conditional_edges(
        "room_tools",
        after_tools,
        {
            "room_agent": "room_agent",
            "post_rooms": "post_rooms",
            "__end__": "__end__",
        },
    )

    # post_rooms always ends (hardcoded response, no tool calls)
    workflow.add_edge("post_rooms", "__end__")

    return workflow.compile()


__all__ = ["create_room_agent"]
