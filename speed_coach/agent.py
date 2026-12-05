"""LangGraph tool-calling coach agent.

Graph:

    START -> agent --(tool_calls?)--> tools -> agent -> ... -> END

The agent node calls the chat model (with tools bound); the tools node executes
requested tools against live telemetry / run history and appends ToolMessages.
Every invocation records a trace (tool calls, outputs, per-stage timings) that
the evaluation harness uses for numeric-grounding and latency metrics.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph

from .llm import compose_answer, route_question
from .tools import CoachContext, make_tools
from .units import fmt_duration, fmt_pace

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Speed Coach, a running coach speaking through the runner's headphones mid-run.

Rules:
- Answer in at most 2 short sentences (about 30 words). The runner is listening, not reading.
- ALWAYS call a tool to get numbers. Never guess or estimate pace, distance, time, heart rate or zone.
- Only state numbers that appear in tool results (or in the runner's question). Do not do your own arithmetic
  when a tool already gives the figure.
- Write paces as m:ss /km (e.g. 5:42 /km), durations as m:ss, distances in km, heart rate in bpm.
- Lead with the direct answer, then at most one piece of advice.
- If heart rate is above the target zone, say so and suggest easing off. Safety beats pace goals.
- For comparisons with past runs or progress, use compare_with_past_runs / get_progress_trend.
- If a question is outside running (or a tool has no data), say briefly what you can help with.
"""


# Shorter prompt for the optimized variant (fewer tokens -> faster on small local models).
COMPACT_PROMPT = """You are a running coach talking in the runner's headphones mid-run.
Always call a tool to get numbers. Answer in 1-2 short sentences, reusing the tool's "summary" wording and
numbers exactly. Never invent or recalculate numbers. If heart rate is above the target zone, tell them to ease off.
If the question isn't about the run, say you can help with pace, distance, heart rate and past runs."""

VARIANTS = ("baseline", "optimized")


@dataclass
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    output: str
    ms: float


@dataclass
class AgentResult:
    question: str
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    llm_calls: int = 0
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    total_ms: float = 0.0
    error: str | None = None
    route: str = "llm"  # "llm" (LangGraph agent) or "fast" (router + template, no LLM call)

    @property
    def tools_used(self) -> list[str]:
        return [t.name for t in self.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Trace:
    max_rounds: int
    rounds: int = 0
    llm_calls: int = 0
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


class CoachAgent:
    def __init__(
        self,
        llm: BaseChatModel,
        ctx: CoachContext,
        tools: list[BaseTool] | None = None,
        max_tool_rounds: int = 3,
        memory_turns: int = 2,
        system_prompt: str | None = None,
        variant: str = "optimized",
    ) -> None:
        """variant:
        baseline  - v0.1 behaviour: full tool descriptions, long prompt, every question goes to the LLM.
        optimized - tool outputs lead with a 'summary' sentence, one-line tool descriptions, short prompt,
                    and a fast path that answers simple single-intent questions without calling the LLM.
        """
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        optimized = variant == "optimized"
        self.fast_path = optimized
        if system_prompt is None:
            system_prompt = COMPACT_PROMPT if optimized else SYSTEM_PROMPT
        self.ctx = ctx
        self.tools = tools or make_tools(ctx, summaries=optimized, compact=optimized)
        self.tools_by_name = {t.name: t for t in self.tools}
        self.llm = llm
        self.llm_with_tools = llm.bind_tools(self.tools)
        self.max_tool_rounds = max_tool_rounds
        self.memory_turns = memory_turns
        self.system_prompt = system_prompt
        self._memory: list[BaseMessage] = []
        self.graph = self._build()

    # ----------------------------------------------------------------- graph
    def _build(self):
        def agent_node(state: MessagesState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
            tr: _Trace = config["configurable"]["trace"]
            # Out of tool budget -> force a final answer without tools.
            out_of_budget = tr.rounds >= tr.max_rounds
            model = self.llm if out_of_budget else self.llm_with_tools
            t0 = time.perf_counter()
            msg = model.invoke(state["messages"])
            tr.llm_ms += (time.perf_counter() - t0) * 1000
            tr.llm_calls += 1
            if out_of_budget and isinstance(msg, AIMessage) and msg.tool_calls:
                msg = AIMessage(content=_text(msg))  # drop further tool requests; empty -> fallback answer
            return {"messages": [msg]}

        def tools_node(state: MessagesState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
            tr: _Trace = config["configurable"]["trace"]
            tr.rounds += 1
            last = state["messages"][-1]
            out: list[BaseMessage] = []
            for call in getattr(last, "tool_calls", []) or []:
                t0 = time.perf_counter()
                tool = self.tools_by_name.get(call["name"])
                try:
                    if tool is None:
                        raise KeyError(f"unknown tool {call['name']}")
                    content = tool.invoke(call.get("args") or {})
                except Exception as e:  # tool errors go back to the model, not up the stack
                    content = json.dumps({"error": str(e)})
                ms = (time.perf_counter() - t0) * 1000
                tr.tool_ms += ms
                tr.tool_calls.append(ToolCallRecord(call["name"], dict(call.get("args") or {}), str(content), ms))
                out.append(ToolMessage(content=str(content), tool_call_id=call["id"], name=call["name"]))
            return {"messages": out}

        def route(state: MessagesState) -> str:
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        g = StateGraph(MessagesState)
        g.add_node("agent", agent_node)
        g.add_node("tools", tools_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        return g.compile()

    # ------------------------------------------------------------------- api
    def ask(self, question: str) -> AgentResult:
        if self.fast_path:
            fast = self._try_fast_path(question)
            if fast is not None:
                return fast
        tr = _Trace(max_rounds=self.max_tool_rounds)
        msgs: list[BaseMessage] = [SystemMessage(self.system_prompt), *self._memory, HumanMessage(question)]
        t0 = time.perf_counter()
        error = None
        try:
            final = self.graph.invoke(
                {"messages": msgs},
                config={"configurable": {"trace": tr}, "recursion_limit": 2 * self.max_tool_rounds + 4},
            )
            answer = _text(final["messages"][-1])
            if not answer.strip():
                raise ValueError("empty answer")
        except Exception as e:  # model down / timeout: never leave the runner without an answer
            log.warning("agent failed: %s", e)
            error = f"{type(e).__name__}: {e}"
            answer = self.fallback_answer()
        total = (time.perf_counter() - t0) * 1000
        self._remember(question, answer)
        return AgentResult(
            question=question,
            answer=answer.strip(),
            tool_calls=tr.tool_calls,
            llm_calls=tr.llm_calls,
            llm_ms=round(tr.llm_ms, 1),
            tool_ms=round(tr.tool_ms, 2),
            total_ms=round(total, 1),
            error=error,
        )

    def _try_fast_path(self, question: str) -> AgentResult | None:
        """Hybrid routing: a clear single-intent question ('what's my pace?') is answered by the keyword
        router + a template in a few ms. Anything ambiguous, multi-part or unrecognised goes to the LLM."""
        calls = route_question(question)
        if len(calls) != 1:
            return None
        name, args = calls[0]
        tool = self.tools_by_name.get(name)
        if tool is None:
            return None
        t0 = time.perf_counter()
        try:
            out = str(tool.invoke(args))
            answer = compose_answer(question, {name: json.loads(out)})
        except Exception as e:  # fall back to the LLM rather than fail
            log.info("fast path failed (%s); using LLM", e)
            return None
        ms = (time.perf_counter() - t0) * 1000
        self._remember(question, answer)
        return AgentResult(
            question=question,
            answer=answer,
            tool_calls=[ToolCallRecord(name, dict(args), out, ms)],
            llm_calls=0,
            tool_ms=round(ms, 2),
            total_ms=round(ms, 1),
            route="fast",
        )

    def reset_memory(self) -> None:
        self._memory.clear()

    def _remember(self, q: str, a: str) -> None:
        self._memory += [HumanMessage(q), AIMessage(a)]
        self._memory = self._memory[-2 * self.memory_turns:]

    def fallback_answer(self) -> str:
        s = self.ctx.session.snapshot()
        hr = f" Heart rate {s.heart_rate} bpm." if s.heart_rate else ""
        return (f"Coach model unavailable. {s.distance_km:.2f} km in {fmt_duration(s.elapsed_s)}, "
                f"pace {fmt_pace(s.current_pace_s_per_km)} /km.{hr}")


def _text(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    # Anthropic-style content blocks
    return " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
