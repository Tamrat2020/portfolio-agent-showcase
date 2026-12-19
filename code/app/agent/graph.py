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

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt
from opentelemetry.trace import Status, StatusCode

from app.agent.prompts import SYSTEM_PROMPT
from app.telemetry import DEMO_PAYLOAD, safe_args, tracer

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


# ---- tracing: one span per graph step, with safe details ----


PAYLOAD_CHARS = 1200  # per payload field shown in the demo's flow panel


def _payload(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= PAYLOAD_CHARS else text[:PAYLOAD_CHARS] + "…"


def _reply_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def make_tool_tracer(
    payloads: bool,
) -> Callable[[ToolCallRequest, Any], Awaitable[ToolMessage | Command]]:
    """ToolNode hook: a span per tool call (MCP and in-process tools alike), with
    the arguments (ids/statuses as-is, free text only as its length) and outcome.
    An MCP tool's client + server spans nest inside it. payloads=True (the public
    demo, fictional data) also keeps the full arguments and result for the
    visitor's flow panel; those never leave the process (see telemetry)."""

    async def traced_tool_call(request: ToolCallRequest, execute: Any) -> ToolMessage | Command:
        call = request.tool_call
        attributes: dict[str, Any] = {
            "langgraph.node": "tools",
            "tool.name": call["name"],
            "tool.read_only": call["name"] in READ_ONLY_TOOLS,
            **safe_args(call.get("args") or {}),
        }
        if payloads:
            attributes[DEMO_PAYLOAD + "arguments"] = _payload(call.get("args") or {})
        with tracer.start_as_current_span(f"tool {call['name']}", attributes=attributes) as span:
            result = await execute(request)
            if isinstance(result, ToolMessage):
                span.set_attribute("tool.status", result.status)
                if result.status == "error":
                    span.set_status(Status(StatusCode.ERROR, "tool returned an error"))
                span.set_attribute("tool.result_chars", len(str(result.content)))
                if payloads:
                    span.set_attribute(DEMO_PAYLOAD + "result", _payload(result.content))
            return result

    return traced_tool_call


def _usage_details(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage_metadata", None) or {}
    meta = getattr(response, "response_metadata", None) or {}
    details = {
        "llm.model": meta.get("model_name") or meta.get("model"),
        "llm.stop_reason": meta.get("stop_reason"),
        "llm.input_tokens": usage.get("input_tokens"),
        "llm.output_tokens": usage.get("output_tokens"),
        "llm.tool_calls": [c["name"] for c in getattr(response, "tool_calls", None) or []],
    }
    return {k: v for k, v in details.items() if v is not None}


def build_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str = SYSTEM_PROMPT,  # the public demo passes its own
    trace_payloads: bool = False,  # demo only: keep step payloads for the flow panel
) -> CompiledStateGraph:
    # bind_tools sends the tool schemas with every request. tool_choice stays at
    # the default ("auto"): Claude decides whether to call a tool. Forcing a tool
    # is rejected by Sonnet 5.5 / Opus 5.5 anyway.
    model_with_tools = model.bind_tools(tools)

    async def call_model(state: AgentState) -> dict:
        # The system prompt is prepended per call, not stored in state, so changing
        # the prompt applies to old conversations too.
        history = close_dangling_tool_calls(state["messages"])
        with tracer.start_as_current_span(
            "langgraph.node agent",
            attributes={"langgraph.node": "agent", "llm.messages_in": len(history) + 1},
        ) as span:
            response = await model_with_tools.ainvoke([SystemMessage(system_prompt), *history])
            span.set_attributes(_usage_details(response))
            if trace_payloads:
                if text := _reply_text(response):
                    span.set_attribute(DEMO_PAYLOAD + "reply", _payload(text))
                if response.tool_calls:
                    calls = [{"tool": c["name"], "args": c["args"]} for c in response.tool_calls]
                    span.set_attribute(DEMO_PAYLOAD + "tool_calls", _payload(calls))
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
        # interrupt() pauses by RAISING GraphInterrupt: a normal pause, not an error.
        with tracer.start_as_current_span(
            "langgraph.node review",
            attributes={
                "langgraph.node": "review",
                "approval.tools": [c["name"] for c in last.tool_calls],
            },
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            if trace_payloads:
                calls = [{"tool": c["name"], "args": c["args"]} for c in last.tool_calls]
                span.set_attribute(DEMO_PAYLOAD + "proposed_change", _payload(calls))
            try:
                approved = interrupt(
                    {
                        "tool_calls": [
                            {"name": c["name"], "args": c["args"]} for c in last.tool_calls
                        ]
                    }
                )
            except GraphInterrupt:
                span.set_attribute("approval.state", "paused: waiting for approval")
                raise
            span.set_attribute("approval.state", "approved" if approved is True else "rejected")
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
    graph.add_node(
        "tools",
        ToolNode(tools, handle_tool_errors=True, awrap_tool_call=make_tool_tracer(trace_payloads)),
    )
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
