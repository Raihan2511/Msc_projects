"""State management for the multi-agent system."""

from typing import Dict, Any, List
from langgraph.graph import MessagesState


class MultiAgentState(MessagesState):
    """Extended state that includes multi-agent context."""
    current_agent: str = "orchestrator"
    previous_agent: str = "orchestrator"
    conversation_context: Dict[str, Any] = {}
    user_data: Dict[str, Any] = {}
    routing_history: List[Dict[str, str]] = []
    # Note: booking_context removed - using message history for persistence



__all__ = ["MultiAgentState"]
