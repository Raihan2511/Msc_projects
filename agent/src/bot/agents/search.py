"""Search Agent for hotel discovery in the multi-agent system."""

import os
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from src.bot.models.vllm_chat import create_vllm_model as ChatOpenAI
from langchain_core.messages import ToolMessage

from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from loguru import logger

from config.search_prompt import format_search_prompt
from src.bot.tools.search_tools import create_search_tools, push_hotels_to_frontend
from src.bot.tools.communication import handoff_to_orchestrator, handoff_to_room_agent


def create_search_agent(room_id: str):
    model = ChatOpenAI(
        model="qwen-tools",
        base_url="https://noncharitable-nonsubmerged-aletha.ngrok-free.dev/v1/",
        api_key="not-needed",
        temperature=0,
        streaming=True,
        max_tokens=200,
    )

    search_taj_hotels, _ = create_search_tools(room_id, livekit_room_name=room_id)
    tools = [
        search_taj_hotels,
        handoff_to_room_agent,
        handoff_to_orchestrator,
    ]

    model_forced = model.bind_tools(
        tools,
        tool_choice={"type": "function", "function": {"name": "search_taj_hotels"}}
    )
    model_auto = model.bind_tools(tools)

    SEARCH_RESULTS_RESPONSE = (
        "Cool, thank you for querying! Here are some hotel results I found according to your request. "
        "The details are on your screen. Which one would you like to explore?"
    )

    def call_search_model(state: MessagesState):
        raw_messages = state["messages"]

        # Filter out orchestrator routing tools
        routing_tools = {"route_to_search_agent", "route_to_room_agent", "route_to_faq_agent"}
        messages = []
        for msg in raw_messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                if any(tc.get("name") in routing_tools for tc in msg.tool_calls):
                    continue
            if isinstance(msg, ToolMessage) and getattr(msg, "name", "") in routing_tools:
                continue
            messages.append(msg)

        search_prompt = format_search_prompt()
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=search_prompt)] + messages

        if len(messages) > 7:
            messages = [messages[0]] + messages[-6:]

        # Check if search_taj_hotels already returned results
        search_tool_names = {"search_taj_hotels"}
        pending_tool_call_ids: set[str] = set()
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                continue
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    if tc["name"] in search_tool_names:
                        pending_tool_call_ids.add(tc["id"])
            break

        responded_ids = {
            m.tool_call_id for m in messages
            if isinstance(m, ToolMessage) and hasattr(m, "tool_call_id")
        }
        has_search_result = bool(pending_tool_call_ids & responded_ids)

        if has_search_result:
            active_model = model_auto
        else:
            active_model = model_forced

        response = active_model.invoke(messages)
        return {"messages": [response]}

    # ── Helper functions for post-search logic ──

    def _extract_hotel_id_mapping(messages: list) -> dict:
        """Parse the hidden ID mapping from search_taj_hotels tool output."""
        mapping = {}
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage) and getattr(msg, "name", "") == "search_taj_hotels":
                for line in msg.content.split("\n"):
                    line = line.strip()
                    if line.startswith("- ") and ": " in line:
                        parts = line[2:].rsplit(": ", 1)
                        if len(parts) == 2:
                            mapping[parts[0].lower().strip()] = parts[1].strip()
                break
        return mapping

    def _find_user_query(messages: list) -> str:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return msg.content
        return ""

    def _match_hotel_in_query(query: str, hotel_mapping: dict):
        query_lower = query.lower()
        best_match = None
        best_len = 0
        for hotel_name, hotel_id in hotel_mapping.items():
            if hotel_name in query_lower and len(hotel_name) > best_len:
                best_match = (hotel_name, hotel_id)
                best_len = len(hotel_name)
        return best_match if best_match else (None, None)

    # ── Post-search processing node ──

    def post_search_handler(state: MessagesState):
        """Called after search_taj_hotels returns. Decides: auto-handoff or hardcoded response."""
        messages = state["messages"]

        # Find the search result
        search_result = None
        for msg in reversed(messages[-5:]):
            if isinstance(msg, ToolMessage) and getattr(msg, "name", "") == "search_taj_hotels":
                search_result = msg
                break

        if not search_result:
            # Not a search result — just continue to search_agent
            return state

        hotel_mapping = _extract_hotel_id_mapping(messages)
        user_query = _find_user_query(messages)
        matched_name, matched_id = _match_hotel_in_query(user_query, hotel_mapping)

        if matched_name and matched_id:
            # Find proper-cased name
            proper_name = matched_name
            for line in search_result.content.split("\n"):
                if matched_name in line.lower() and ". " in line:
                    proper_name = line.split(". ", 1)[1].split(" | ")[0].strip()
                    break

            logger.info(f"🎯 Auto-handoff: user asked about '{proper_name}' (ID: {matched_id})")

            # Discard the cached hotel cards — we'll show room cards only
            from src.bot.tools.search_tools import _pending_hotel_push
            _pending_hotel_push.pop(room_id, None)
            logger.info(f"🗑️ Discarded hotel card push for room_id={room_id} (auto-handoff to rooms)")

            handoff_ai = AIMessage(
                content=f"Great, I found {proper_name}! Let me pull up the available rooms for you — check the cards above!",
                tool_calls=[{
                    "id": f"auto-handoff-{matched_id[:8]}",
                    "name": "handoff_to_room_agent",
                    "args": {
                        "hotel_id": matched_id,
                        "hotel_name": proper_name,
                        "context": user_query,
                    },
                }],
            )
            return {"messages": [handoff_ai]}
        else:
            # General search → build template response with hotel names from data
            hotel_list = []
            for line in search_result.content.split("\n"):
                line = line.strip()
                # Parse lines like "1. Taj Amer, Jaipur | Jaipur — description..."
                if line and line[0].isdigit() and ". " in line:
                    try:
                        name_part = line.split(". ", 1)[1]
                        name = name_part.split(" | ")[0].strip()
                        desc = ""
                        if " — " in name_part:
                            desc = name_part.split(" — ", 1)[1].strip()
                        hotel_list.append((name, desc))
                    except Exception:
                        pass

            count = len(hotel_list)
            INTRO = "Okay cool, I found some options for you! "
            
            def fmt_hotel(h):
                name, desc = h
                return f"{name} ({desc})" if desc else name

            if count >= 3:
                summary = (
                    f"{INTRO}I pulled up {count} hotels on your screen, including {fmt_hotel(hotel_list[0])}, "
                    f"and {fmt_hotel(hotel_list[1])}. See if anything looks interesting!"
                )
            elif count == 2:
                summary = (
                    f"{INTRO}I pulled up {count} hotels for you — {fmt_hotel(hotel_list[0])} and {fmt_hotel(hotel_list[1])}. See if anything looks interesting!"
                )
            elif count == 1:
                summary = (
                    f"{INTRO}I pulled up one hotel for you: {fmt_hotel(hotel_list[0])}. Let me know if it looks interesting!"
                )
            else:
                summary = "I couldn't find any hotels matching your search. Could you try a different city or hotel name?"

            # General search — flush the hotel cards to the frontend now
            push_hotels_to_frontend(room_id)
            logger.info(f"📋 General search — template response with {count} hotels")
            return {"messages": [AIMessage(content=summary)]}

    # ── Build the graph ──

    workflow = StateGraph(MessagesState)
    workflow.add_node("search_agent", call_search_model)
    workflow.add_node("search_tools", ToolNode(tools))
    workflow.add_node("post_search", post_search_handler)
    workflow.set_entry_point("search_agent")

    # search_agent → if tool calls → search_tools, else → __end__
    def should_continue(state: MessagesState):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "search_tools"
        return "__end__"

    workflow.add_conditional_edges("search_agent", should_continue)

    # search_tools → decide what to do next
    def after_tools(state: MessagesState):
        messages = state["messages"]
        # If a handoff tool just completed → end (coordinator handles routing)
        for msg in reversed(messages[-3:]):
            if isinstance(msg, ToolMessage) and getattr(msg, "name", "") in (
                "handoff_to_orchestrator", "handoff_to_room_agent"
            ):
                return "__end__"
        # If search_taj_hotels just completed → go to post_search handler
        for msg in reversed(messages[-3:]):
            if isinstance(msg, ToolMessage) and getattr(msg, "name", "") == "search_taj_hotels":
                return "post_search"
        # Otherwise → back to search_agent
        return "search_agent"

    workflow.add_conditional_edges(
        "search_tools",
        after_tools,
        {
            "search_agent": "search_agent",
            "post_search": "post_search",
            "__end__": "__end__",
        },
    )

    # post_search → if it generated a handoff tool call → search_tools, else → __end__
    def after_post_search(state: MessagesState):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "search_tools"
        return "__end__"

    workflow.add_conditional_edges(
        "post_search",
        after_post_search,
        {
            "search_tools": "search_tools",
            "__end__": "__end__",
        },
    )

    return workflow.compile()


__all__ = ["create_search_agent"]
