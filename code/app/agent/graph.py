# Excerpt from Tamrat Damtew's private portfolio-agent repository (full source on request).
# © 2026 Tamrat Damtew. All rights reserved.

"""The agent loop, built by hand as a LangGraph StateGraph.

    START -> agent --(tool calls?)--> tools --+
               ^          | no                 |
               |          v                    |
               |         END                   |
               +-------------------------------+

- "agent" node: call Claude with the conversation + tool definitions.
- tools_condition: if Claude's reply contains tool calls, go to "tools", else END.
- "tools" node: run every requested tool, append the results, loop back.

This is the classic ReAct loop. LangGraph has a one-line prebuilt for it; writing it
out keeps every step visible, and gives us the place to add nodes.

Human approval (M4): when a run was started by AUTOMATION (e.g. an email), a
change goes through a "review" node first:

    agent --(wants a change, approval_required)--> review --approved--> tools
                                                      |
                                                      +--rejected--> agent (told "rejected")

`review` calls LangGraph's interrupt(): the run stops, the checkpoint keeps the
exact paused state (for hours, across restarts), and a later
Command(resume=True/False) continues from that point. Chat runs never pause:
Tamrat is the one asking.

State is the message list plus that one flag. `add_messages` is a reducer: nodes
return NEW messages and LangGraph appends them, so no node can accidentally drop
history. The checkpointer saves state after every step, keyed by thread_id - that
is the agent's conversation memory, and it survives restarts.
"""

from collections.abc import Sequence
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from app.agent.prompts import SYSTEM_PROMPT

# Tools that only READ. Everything else needs approval in automated runs - an
# allowlist, so a tool added later is gated by default (fail safe).
READ_ONLY_TOOLS = frozenset({"list_jobs", "get_job", "get_job_match"})

REJECTED_TOOL_RESULT = (
    "Rejected by Tamrat: this action was NOT carried out. Do not retry it or work "
    "around it; finish by saying what was not done."
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    # True for runs started by automation: changes wait for Tamrat's approval.
    # Every run sets it explicitly (chat: False), so it never leaks between runs.
    approval_required: NotRequired[bool]


def needs_approval(message: AIMessage) -> bool:
    return any(call["name"] not in READ_ONLY_TOOLS for call in message.tool_calls)


INTERRUPTED_TOOL_RESULT = "Not run: the previous turn was interrupted before this tool executed."


def close_dangling_tool_calls(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Give every unanswered tool call an error result.

    The Claude API requires each tool_use to be answered by a tool_result in the
    next message. State is checkpointed after every step, so a turn interrupted
    between "agent" and "tools" (client disconnect, restart, step limit) leaves an
    unanswered call in the saved history - and every later request on that thread
    would fail with a 400. We patch what is SENT, not what is saved: deterministic,
    so the same history always produces the same request.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    fixed: list[AnyMessage] = []
    for message in messages:
        fixed.append(message)
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["id"] not in answered:
                    fixed.append(
                        ToolMessage(
                            INTERRUPTED_TOOL_RESULT,
                            tool_call_id=call["id"],
                            name=call["name"],
                            status="error",
                        )
                    )
    return fixed


def build_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str = SYSTEM_PROMPT,  # the public demo passes its own
) -> CompiledStateGraph:
    # bind_tools sends the tool schemas with every request. tool_choice stays at
    # the default ("auto"): Claude decides whether to call a tool. Forcing a tool
    # is rejected by Sonnet 5.5 / Opus 5.5 anyway.
    model_with_tools = model.bind_tools(tools)

    async def call_model(state: AgentState) -> dict:
        # The system prompt is prepended per call, not stored in state, so changing
        # the prompt applies to old conversations too.
        history = close_dangling_tool_calls(state["messages"])
        response = await model_with_tools.ainvoke([SystemMessage(system_prompt), *history])
        return {"messages": [response]}

    def route(state: AgentState) -> Literal["tools", "review", "__end__"]:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return END
        if state.get("approval_required") and needs_approval(last):
            return "review"
        return "tools"

    def review(state: AgentState) -> Command[Literal["tools", "agent"]]:
        # On resume LangGraph re-runs this node FROM THE TOP, and interrupt() then
        # returns the resume value instead of pausing. So nothing before it may
        # have side effects (sending the Telegram message happens outside the graph).
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)  # guaranteed by route()
        approved = interrupt(
            {"tool_calls": [{"name": c["name"], "args": c["args"]} for c in last.tool_calls]}
        )
        if approved is True:  # strictly True: any other resume value means "no"
            return Command(goto="tools")
        # Rejected: answer EVERY call in the batch (the API requires a result per
        # tool_use), run none of them, and let the model wrap up.
        rejected: list[Any] = [
            ToolMessage(REJECTED_TOOL_RESULT, tool_call_id=c["id"], name=c["name"], status="error")
            for c in last.tool_calls
        ]
        return Command(goto="agent", update={"messages": rejected})

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("review", review)
    # handle_tool_errors: a failing tool becomes an error ToolMessage the model can
    # read and recover from ("Job 7 not found" -> ask the user), not a crash.
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
