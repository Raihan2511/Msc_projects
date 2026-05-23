"""Inter-agent communication tools."""

import os
import json
import requests
from langchain_core.tools import tool
from loguru import logger


@tool
def route_to_welcome_greetings_agent(query: str, context: str = ""):
    """Route a booking request to the welcome and greetings agent.

    Use this when a guest wants to:
    - Make a new reservation
    - Book a room
    - Check availability for a booking

    This will start the multi-step booking process with proper greeting and information gathering.

    Args:
        query: The guest's booking request or question
        context: Additional context about the conversation

    Returns:
        Empty string - routing is handled internally
    """
    # The coordinator will read the tool call arguments directly
    # No need to return anything that would be displayed
    return ""


@tool
def route_to_faq_agent(query: str, context: str = ""):
    """Route a FAQ query to the FAQ agent.

    Args:
        query: The specific FAQ question or request
        context: Additional context about the conversation

    Returns:
        Empty string - routing is handled internally
    """
    # The coordinator will read the tool call arguments directly
    # No need to return anything that would be displayed
    return ""


@tool
def route_to_search_agent(query: str, context: str = ""):
    """Route a hotel search or discovery query to the search agent.

    Use this when a guest wants to:
    - Search for hotels by location, city, or region
    - Find hotels with specific amenities (spa, pool, beach, etc.)
    - Explore or discover hotel options across brands
    - Look up a specific property by name
    - Find hotels for an occasion
    - Browse room options at a hotel

    Args:
        query: The guest's search or discovery request
        context: Additional context about the conversation

    Returns:
        Empty string - routing is handled internally
    """
    return ""


@tool
def route_to_room_agent(query: str, hotel_name: str = "", context: str = ""):
    """Route directly to the room agent when the guest asks about rooms in a specific hotel.

    Use this when the guest explicitly names a hotel and wants to see its room options.

    Args:
        query: The guest's exact room request
        hotel_name: The hotel name as mentioned by the guest
        context: Any additional context about preferences

    Returns:
        Empty string - routing is handled internally
    """
    return ""

@tool
def handoff_to_orchestrator(query: str = "", context: str = ""):
    """Signal the orchestrator to resume control for follow-up questions or new intents."""
    # Coordinator inspects tool arguments directly; nothing needs to be returned to the guest.
    return ""


@tool
def handoff_to_room_agent(hotel_id: str, hotel_name: str, context: str = ""):
    """Handoff from the search agent to the room agent after the guest selects a hotel."""
    return ""


@tool
def handoff_to_search_agent(query: str = "", context: str = ""):
    """Handoff from the room agent back to the search agent."""
    return ""





@tool
def handoff_to_closing(
    context: str = ""
):
    """Handoff to the closing agent after successful booking confirmation.

    Use this tool when the booking has been successfully confirmed.
    This signals the end of the booking process and transitions to a graceful closing of the conversation.

    Args:
        context: Any additional context or details about the booking to be conveyed during closing.

    Returns:
        Empty string - handoff is handled internally
    """
    return ""
