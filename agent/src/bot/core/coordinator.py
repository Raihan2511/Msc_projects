"""Simple multi-agent coordinator for the hotel booking system."""

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph
from langgraph.checkpoint.memory import MemorySaver
from loguru import logger
from src.bot.models.vllm_chat import _parse_tool_calls

from .state import MultiAgentState
from ..agents import create_orchestrator_agent, create_faq_agent, create_search_agent, create_room_agent


class SimpleMultiAgentCoordinator:
    """Simple coordinator that manages agent routing."""

    def __init__(self, room_id: str = "default", from_number: str = "Unknown"):
        self.room_id = room_id
        self.from_number = from_number
        self.agents = {}
        self._setup_agents()

    def _setup_agents(self):
        """Initialize all agents."""
        try:
            self.agents["orchestrator"] = create_orchestrator_agent(mobile_number=self.from_number)
            self.agents["faq"] = create_faq_agent(self.room_id)
            self.agents["search"] = create_search_agent(self.room_id)
            self.agents["room"] = create_room_agent(self.room_id)
            logger.info("✅ Agents initialized")
        except Exception as e:
            logger.error(f"Failed to initialize agents: {e}")
            raise

    def create_graph(self):
        """Create a simple multi-agent workflow."""
        
        def handle_message(state: MultiAgentState):
            """Process the current message with the appropriate agent."""
            messages = state["messages"]
            current_agent = state.get("current_agent", "orchestrator")
            
            # Get the agent
            agent = self.agents.get(current_agent, self.agents["orchestrator"])
            
            try:
                # Call the agent
                result = agent.invoke({"messages": messages})
                result_messages = result["messages"]

                # ── Post-process: promote raw JSON tool_calls from content ──
                # The fine-tuned model outputs tool calls as plain JSON text.
                # ChatOpenAI leaves them in AIMessage.content; LangGraph never
                # sees them. We borrow _parse_tool_calls from vllm_chat.py to
                # fix this without touching any agent file.
                fixed_messages = []
                for msg in result_messages:
                    if (
                        isinstance(msg, AIMessage)
                        and not msg.tool_calls
                        and isinstance(msg.content, str)
                        and msg.content.strip()
                    ):
                        tool_calls, remaining = _parse_tool_calls(msg.content)
                        if tool_calls:
                            logger.debug(f"🔧 Promoted {len(tool_calls)} tool call(s) from content for agent '{current_agent}'")
                            msg = AIMessage(
                                content=remaining,
                                tool_calls=tool_calls,
                                id=msg.id,
                                additional_kwargs=msg.additional_kwargs,
                            )
                    fixed_messages.append(msg)

                return {
                    "messages": fixed_messages,
                    "current_agent": current_agent
                }
            except Exception as e:
                logger.error(f"Error with {current_agent}: {e}")
                # Add error message and fallback to orchestrator
                error_msg = AIMessage(content="I encountered an error. Let me try to help you.")
                return {
                    "messages": messages + [error_msg],
                    "current_agent": "orchestrator"
                }

        def check_routing(state: MultiAgentState):
            """Check if we need to route to another agent."""
            messages = state["messages"]
            current_agent = state.get("current_agent", "orchestrator")
            
            logger.info(f"🔍 check_routing: current_agent={current_agent}, messages={len(messages)}")
            
            if not messages:
                logger.info("No messages, ending")
                return "end"
            
            last_message = messages[-1]
            logger.info(f"Last message type: {type(last_message).__name__}, has_tool_calls: {hasattr(last_message, 'tool_calls') and bool(getattr(last_message, 'tool_calls', None))}")
            
            # Check for routing tool calls in orchestrator messages
            if current_agent == "orchestrator":
                # Check if last message is AIMessage with tool calls
                if isinstance(last_message, AIMessage) and last_message.tool_calls:
                    for tool_call in last_message.tool_calls:
                        logger.info(f"Found tool call: {tool_call['name']}")
                        if tool_call["name"] == "route_to_search_agent":
                            logger.info("🔄 Routing to search agent")
                            return "route_to_search"
                        if tool_call["name"] == "route_to_room_agent":
                            logger.info("🔄 Routing to room agent")
                            return "route_to_room"
                        # Route to FAQ agent
                        if tool_call["name"] == "route_to_faq_agent":
                            logger.info("🔄 Routing to FAQ agent")
                            return "route_to_faq"
                       
                # Check if last message is ToolMessage (tools have completed)
                # This handles the case where multiple tools were called in parallel
                elif isinstance(last_message, ToolMessage):
                    # Look backwards through messages to find any ToolMessage from routing tools
                    # Check recent ToolMessages (in case of parallel tool calls)
                    for msg in reversed(messages[-10:]):  # Check last 10 messages
                        if isinstance(msg, ToolMessage):
                            # Check if this is a routing tool
                            if hasattr(msg, 'name') and msg.name in ['route_to_faq_agent', 'route_to_search_agent', 'route_to_room_agent']:
                                if msg.name == 'route_to_faq_agent':
                                    logger.info("🔄 Routing to FAQ agent (detected from ToolMessage)")
                                    return "route_to_faq"
                                elif msg.name == 'route_to_search_agent':
                                    logger.info("🔄 Routing to search agent (detected from ToolMessage)")
                                    return "route_to_search"
                                elif msg.name == 'route_to_room_agent':
                                    logger.info("🔄 Routing to room agent (detected from ToolMessage)")
                                    return "route_to_room"
                    
                    # If no routing tools found, but we have ToolMessages, orchestrator should continue
                    # (e.g., after describe_room_to_guest, get_room_availability_room, etc.)
                    logger.info("⏭️  Regular tools completed, continuing with orchestrator")
                    return "end"  # Return to orchestrator to generate response based on tool results

            elif current_agent == "search":
                if isinstance(last_message, AIMessage) and last_message.tool_calls:
                    for tool_call in last_message.tool_calls:
                        if tool_call["name"] == "handoff_to_room_agent":
                            logger.info("🔄 Handoff to room agent")
                            return "handoff_to_room"
                        if tool_call["name"] == "handoff_to_orchestrator":
                            logger.info("🔄 Handoff to orchestrator")
                            return "back_to_orchestrator"
                elif isinstance(last_message, ToolMessage):
                    for msg in reversed(messages[-10:]):
                        if isinstance(msg, ToolMessage):
                            if hasattr(msg, 'name') and msg.name in ['handoff_to_room_agent', 'handoff_to_orchestrator']:
                                if msg.name == 'handoff_to_room_agent':
                                    logger.info("🔄 Handoff to room agent (detected from ToolMessage)")
                                    return "handoff_to_room"
                                if msg.name == 'handoff_to_orchestrator':
                                    logger.info("🔄 Handoff to orchestrator (detected from ToolMessage)")
                                    return "back_to_orchestrator"
                if isinstance(last_message, AIMessage) and not last_message.tool_calls:
                    logger.info("✅ Search agent done, ending conversation")
                    return "end"

            elif current_agent == "room":
                if isinstance(last_message, AIMessage) and last_message.tool_calls:
                    for tool_call in last_message.tool_calls:
                        if tool_call["name"] == "handoff_to_search_agent":
                            logger.info("🔄 Handoff to search agent")
                            return "handoff_to_search"
                        if tool_call["name"] == "handoff_to_orchestrator":
                            logger.info("🔄 Handoff to orchestrator")
                            return "back_to_orchestrator"
                elif isinstance(last_message, ToolMessage):
                    for msg in reversed(messages[-10:]):
                        if isinstance(msg, ToolMessage):
                            if hasattr(msg, 'name') and msg.name in ['handoff_to_search_agent', 'handoff_to_orchestrator']:
                                if msg.name == 'handoff_to_search_agent':
                                    logger.info("🔄 Handoff to search agent (detected from ToolMessage)")
                                    return "handoff_to_search"
                                if msg.name == 'handoff_to_orchestrator':
                                    logger.info("🔄 Handoff to orchestrator (detected from ToolMessage)")
                                    return "back_to_orchestrator"
                if isinstance(last_message, AIMessage) and not last_message.tool_calls:
                    logger.info("✅ Room agent done, ending conversation")
                    return "end"
            
            # If we're in FAQ agent and got a response, end directly
            elif current_agent == "faq":
                # If the FAQ agent returned results (no tool calls), end
                if isinstance(last_message, AIMessage) and not last_message.tool_calls:
                    logger.info("✅ FAQ agent done, ending conversation")
                    return "end"
                else:
                    logger.info(f"FAQ agent still working: tool_calls={getattr(last_message, 'tool_calls', None)}")

            logger.info("🏁 Ending conversation")
            return "end"

        # def route_to_concierge(state: MultiAgentState):
        #     """Route to the concierge agent."""
        #     messages = state["messages"]

        #     # Find the routing request
        #     for msg in reversed(messages):
        #         if isinstance(msg, AIMessage) and msg.tool_calls:
        #             for tool_call in msg.tool_calls:
        #                 if tool_call["name"] == "route_to_concierge_agent":
        #                     query = tool_call["args"].get("query", "")
        #                     context = tool_call["args"].get("context", "")

        #                     # Create message for concierge agent
        #                     concierge_query = HumanMessage(
        #                         content=f"Context: {context}\n\nUser Query: {query}"
        #                     )

        #                     logger.info(f"🔄 Routing to concierge agent")

        #                     return {
        #                         "messages": messages + [concierge_query],
        #                         "current_agent": "concierge"
        #                     }

        #     return state
        
        def route_to_faq(state: MultiAgentState):
            """Route to the FAQ agent."""
            messages = state["messages"]

            # Find the routing request
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call["name"] == "route_to_faq_agent":
                            query = tool_call["args"].get("query", "")
                            context = tool_call["args"].get("context", "")

                            # Create message for FAQ agent
                            faq_query = HumanMessage(
                                content=f"Context: {context}\n\nUser Query: {query}"
                            )

                            logger.info(f"🔄 Routing to FAQ agent")
                            recent_messages = messages[-6:] if len(messages) > 6 else messages
                            return {
                                "messages": recent_messages + [faq_query],
                                "current_agent": "faq"
                            }

            return state

        def route_to_search(state: MultiAgentState):
            messages = state["messages"]
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call["name"] == "route_to_search_agent":
                            query = tool_call["args"].get("query", "")
                            context = tool_call["args"].get("context", "")
                            search_query = HumanMessage(
                                content=f"Context: {context}\n\nUser Query: {query}"
                            )
                            logger.info("🔄 Routing to search agent")
                            recent_messages = messages[-6:] if len(messages) > 6 else messages
                            return {
                                "messages": recent_messages + [search_query],
                                "current_agent": "search"
                            }
            return state

        def route_to_room(state: MultiAgentState):
            messages = state["messages"]
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call["name"] == "route_to_room_agent":
                            query = tool_call["args"].get("query", "")
                            context = tool_call["args"].get("context", "")
                            hotel_name = tool_call["args"].get("hotel_name", "")
                            room_query = HumanMessage(
                                content=f"Hotel Name: {hotel_name}\n\nContext: {context}\n\nUser Query: {query}"
                            )
                            logger.info("🔄 Routing to room agent")
                            recent_messages = messages[-6:] if len(messages) > 6 else messages
                            return {
                                "messages": recent_messages + [room_query],
                                "current_agent": "room"
                            }
                        if tool_call["name"] == "handoff_to_room_agent":
                            hotel_id = tool_call["args"].get("hotel_id", "")
                            hotel_name = tool_call["args"].get("hotel_name", "")
                            context = tool_call["args"].get("context", "")
                            room_query = HumanMessage(
                                content=f"Hotel ID: {hotel_id}\nHotel Name: {hotel_name}\n\nContext: {context}"
                            )
                            logger.info("🔄 Routing to room agent from search handoff")
                            recent_messages = messages[-6:] if len(messages) > 6 else messages
                            return {
                                "messages": recent_messages + [room_query],
                                "current_agent": "room"
                            }
            return state

        def route_to_search_from_handoff(state: MultiAgentState):
            messages = state["messages"]

            # BOUNCE LIMIT: count how many times we've done room→search already.
            # If >= 2, the search agent is looping (hallucinating hotel IDs) — break to orchestrator.
            room_to_search_bounces = sum(
                1 for m in messages
                if isinstance(m, ToolMessage) and getattr(m, "name", "") == "handoff_to_search_agent"
            )
            if room_to_search_bounces >= 2:
                logger.warning(f"🔁 Bounce limit hit ({room_to_search_bounces}x room→search) — breaking loop to orchestrator")
                # Extract last user query for clean orchestrator reset
                last_human = next(
                    (m for m in reversed(messages) if isinstance(m, HumanMessage)),
                    None
                )
                query = last_human.content if last_human else "I need help"
                return {
                    "messages": [HumanMessage(content=query)],
                    "current_agent": "orchestrator"
                }

            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call["name"] == "handoff_to_search_agent":
                            query = tool_call["args"].get("query", "")
                            context = tool_call["args"].get("context", "")
                            search_query = HumanMessage(
                                content=f"Context: {context}\n\nUser Query: {query}"
                            )
                            logger.info("🔄 Routing to search agent from room handoff")
                            return {
                                "messages": messages + [search_query],
                                "current_agent": "search"
                            }
                        if tool_call["name"] == "handoff_to_orchestrator":
                            query = tool_call["args"].get("query", "")
                            logger.info("🔄 Routing back to orchestrator (clean reset)")
                            return {
                                "messages": [HumanMessage(content=query)] if query else messages[-1:],
                                "current_agent": "orchestrator"
                            }
            return state
        def back_to_orchestrator(state: MultiAgentState):
            """Clean reset — go back to orchestrator with just the last user message."""
            messages = state["messages"]
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call["name"] == "handoff_to_orchestrator":
                            query = tool_call["args"].get("query", "")
                            logger.info("🔄 Routing back to orchestrator (clean reset)")
                            if query:
                                return {
                                    "messages": [HumanMessage(content=query)],
                                    "current_agent": "orchestrator"
                                }
            # Fallback: grab last human message
            last_human = next(
                (m for m in reversed(messages) if isinstance(m, HumanMessage)),
                None
            )
            return {
                "messages": [last_human] if last_human else messages[-1:],
                "current_agent": "orchestrator"
            }

        workflow = StateGraph(MultiAgentState)
        
        # Add nodes
        workflow.add_node("handle", handle_message)
        workflow.add_node("route_to_faq", route_to_faq)
        workflow.add_node("route_to_search", route_to_search)
        workflow.add_node("route_to_room", route_to_room)
        workflow.add_node("route_to_search_from_handoff", route_to_search_from_handoff)
        workflow.add_node("back_to_orchestrator", back_to_orchestrator)

        # Set entry point
        workflow.set_entry_point("handle")
        
        # Add routing logic
        workflow.add_conditional_edges(
            "handle",
            check_routing,
            {
                "route_to_faq": "route_to_faq",
                "route_to_search": "route_to_search",
                "route_to_room": "route_to_room",
                "handoff_to_room": "route_to_room",
                "handoff_to_search": "route_to_search_from_handoff",
                "back_to_orchestrator": "back_to_orchestrator",  # ← fixed
                "end": "__end__"
            }
        )
        
        # Connect nodes - all specialized agents go back to handle for continuous conversation
        workflow.add_edge("route_to_faq", "handle")
        workflow.add_edge("route_to_search", "handle")
        workflow.add_edge("route_to_room", "handle")
        workflow.add_edge("route_to_search_from_handoff", "handle")
        workflow.add_edge("back_to_orchestrator", "handle")  # ← new

        logger.info("✅ Simple multi-agent graph ready")
        return workflow.compile(checkpointer=MemorySaver())


def create_unified_multi_agent_system(room_id: str = "default",from_number: str = "Unknown"):
    """
    Create a simple multi-agent system.
    
    Returns:
        Compiled LangGraph workflow
    
    Example:
        >>> system = create_unified_multi_agent_system("room123")
        >>> response = system.invoke({
        ...     "messages": [HumanMessage(content="Check room availability")]
        ... })
    """
    coordinator = SimpleMultiAgentCoordinator(room_id, from_number)
    return coordinator.create_graph()


__all__ = [
    "SimpleMultiAgentCoordinator",
    "create_unified_multi_agent_system"
]
