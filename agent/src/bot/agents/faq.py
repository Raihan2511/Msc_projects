"""FAQ Agent for the multi-agent hotel booking system."""

import os
from langchain_core.messages import SystemMessage
from langchain_openai import AzureChatOpenAI
from src.bot.models.vllm_chat import create_vllm_model as ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from config.faq import get_faq_system_prompt
# from src.bot.processors.openrouter import ChatBrainPowa
from src.bot.tools import get_faq_answer, get_faq, web_search, handoff_to_orchestrator


def create_faq_agent(room_id: str):
    """Create the room availability agent graph."""

    # Initialize the model
    # model = create_vllm_model(temperature=0)
    model= ChatOpenAI(
        model="qwen-tools",
        base_url="https://noncharitable-nonsubmerged-aletha.ngrok-free.dev/v1/",
        api_key="not-needed",
        temperature=0,
        streaming=True,
        max_tokens=150,
    )
    # model = ChatBrainPowa(
    #     api_key=os.getenv("BRAINPOWA_API_KEY"),
    #     model="brainpowa-os-reasoning-120B",
    #     base_url="https://brainpowa-model-garden.dev.az.rezolve.com/v1",
    #     default_headers={
    #         "x-api-key": "PcEOnv8QS-Ib-iHYLP-HHVy_ayi7PXrECDYESjnWx9w",
    #         "Content-Type": "application/json"
    #     },
    #     streaming=True,
    #     temperature=0
        # reasoning_effort="low",
        # max_tokens=1500,
        # extra_body={
        #     "include_reasoning": False
        # }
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
    tools = [get_faq_answer, handoff_to_orchestrator]
    # Force get_faq_answer on first turn — prevents answering from LLM memory
    model_forced = model.bind_tools(tools, tool_choice={"type": "function", "function": {"name": "get_faq_answer"}})
    model_auto = model.bind_tools(tools)

    # Define the function that calls the model
    def call_faq_model(state: MessagesState):
        messages = state['messages']

        faq_prompt = get_faq_system_prompt()
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=faq_prompt)] + messages

        # Prevent context length errors
        if len(messages) > 7:
            messages = [messages[0]] + messages[-6:]

        # Check if get_faq_answer was already called and responded to in this turn.
        # If yes, use model_auto to generate the spoken response.
        # If no, FORCE the model to call get_faq_answer (never answer from memory).
        faq_tool_names = {"get_faq_answer"}
        pending_ids: set[str] = set()
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                continue
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    if tc["name"] in faq_tool_names:
                        pending_ids.add(tc["id"])
            break

        responded_ids = {
            m.tool_call_id for m in messages
            if isinstance(m, ToolMessage) and hasattr(m, "tool_call_id")
        }
        has_faq_result = bool(pending_ids & responded_ids)

        active_model = model_auto if has_faq_result else model_forced
        response = active_model.invoke(messages)
        return {"messages": [response]}

    # Define the graph
    workflow = StateGraph(MessagesState)

    # Add nodes
    workflow.add_node("faq_agent", call_faq_model)
    workflow.add_node("faq_tools", ToolNode(tools))

    # Set entry point
    workflow.set_entry_point("faq_agent")

    # Define conditional edges
    def should_continue(state: MessagesState):
        messages = state['messages']
        last_message = messages[-1]
        if last_message.tool_calls:
            return "faq_tools"
        return "__end__"

    workflow.add_conditional_edges(
        "faq_agent",
        should_continue,
    )
    # Go back to agent after using tools to generate response
    workflow.add_edge("faq_tools", "faq_agent")

    # Compile the graph
    return workflow.compile()


__all__ = ["create_faq_agent"]
