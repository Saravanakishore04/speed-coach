import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from speed_coach.agent import CoachAgent
from speed_coach.eval.numbers import check_grounding
from speed_coach.llm import OfflineCoachModel, route_question
from speed_coach.tools import make_tools


class ScriptedModel(BaseChatModel):
    """Replays fixed AIMessages - exercises the real LangGraph tool loop without an API."""

    script: list[Any]
    i: int = 0
    seen: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append(list(messages))
        step = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        if isinstance(step, Exception):
            raise step
        return ChatResult(generations=[ChatGeneration(message=step)])


def call(name, args=None, id="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": id, "type": "tool_call"}])


def test_tools_return_json(ctx):
    for t in make_tools(ctx):
        out = json.loads(t.invoke({}))
        assert isinstance(out, dict)


def test_offline_agent_end_to_end(ctx):
    agent = CoachAgent(OfflineCoachModel(), ctx, variant="baseline")
    r = agent.ask("what's my pace?")
    snap = ctx.session.snapshot()
    assert r.tools_used == ["get_current_stats"]
    assert snap.to_dict()["current_pace"].split()[0] in r.answer
    assert r.llm_calls == 2 and r.error is None


def test_graph_runs_tool_then_answers(ctx):
    llm = ScriptedModel(script=[call("get_heart_rate_zones"), AIMessage(content="Hold it, you're in zone 2.")])
    agent = CoachAgent(llm, ctx, variant="baseline")
    r = agent.ask("am I in zone 2?")
    assert r.tools_used == ["get_heart_rate_zones"]
    assert r.answer == "Hold it, you're in zone 2."
    # the model saw the tool result on its second call
    assert any(getattr(m, "type", "") == "tool" for m in llm.seen[1])


def test_tool_budget_forces_final_answer(ctx):
    looping = ScriptedModel(script=[call("get_current_stats", id=f"c{i}") for i in range(10)])
    agent = CoachAgent(looping, ctx, max_tool_rounds=2, variant="baseline")
    r = agent.ask("pace?")
    assert len(r.tool_calls) <= 3  # never loops forever


def test_unknown_tool_is_reported_not_raised(ctx):
    llm = ScriptedModel(script=[call("get_weather"), AIMessage(content="I can only help with your run.")])
    r = CoachAgent(llm, ctx, variant="baseline").ask("weather?")
    assert "error" in r.tool_calls[0].output
    assert r.error is None


def test_model_failure_falls_back_to_telemetry(ctx):
    r = CoachAgent(ScriptedModel(script=[TimeoutError("model timed out")]), ctx, variant="baseline").ask("how far?")
    assert r.error and "TimeoutError" in r.error
    assert f"{ctx.session.snapshot().distance_km:.2f} km" in r.answer


def test_grounding_catches_hallucinated_number(ctx):
    llm = ScriptedModel(script=[call("get_current_stats"), AIMessage(content="You're at 4:15 /km and 172 bpm.")])
    r = CoachAgent(llm, ctx, variant="baseline").ask("pace and heart rate?")
    g = check_grounding(r.answer, [t.output for t in r.tool_calls], r.question)
    assert g.score == 0.0 and set(g.ungrounded) == {"4:15", "172"}


def test_conversation_memory(ctx):
    agent = CoachAgent(OfflineCoachModel(), ctx, memory_turns=1)
    agent.ask("how far have I gone?")
    agent.ask("and my pace?")
    assert len(agent._memory) == 2


def test_router():
    assert route_question("what pace for 5k in 30 minutes")[0] == (
        "pace_for_goal", {"target_distance_km": 5.0, "target_time_min": 30}
    )
    assert route_question("should I slow down")[0][0] == "get_heart_rate_zones"
    assert route_question("play music") == []


# ----------------------------------------------------------------- optimized variant
def test_fast_path_skips_llm_for_simple_questions(ctx):
    llm = ScriptedModel(script=[RuntimeError("LLM should not be called")])
    agent = CoachAgent(llm, ctx, variant="optimized")
    r = agent.ask("what's my pace?")
    assert r.route == "fast" and r.llm_calls == 0 and r.error is None
    assert ctx.session.snapshot().to_dict()["current_pace"].split()[0] in r.answer


def test_ambiguous_questions_still_use_llm(ctx):
    llm = ScriptedModel(script=[call("get_current_stats"), AIMessage(content="Looking strong.")])
    agent = CoachAgent(llm, ctx, variant="optimized")
    r = agent.ask("give me a quick update")  # router doesn't recognise this
    assert r.route == "llm" and r.llm_calls == 2


def test_optimized_tools_lead_with_summary_and_baseline_does_not(ctx):
    opt = {t.name: t for t in make_tools(ctx, summaries=True, compact=True)}
    base = {t.name: t for t in make_tools(ctx, summaries=False, compact=False)}
    o = json.loads(opt["pace_for_goal"].invoke({"target_distance_km": 5, "target_time_min": 30}))
    b = json.loads(base["pace_for_goal"].invoke({"target_distance_km": 5, "target_time_min": 30}))
    assert next(iter(o)) == "summary" and o["required_pace"] in o["summary"]
    assert "summary" not in b
    assert len(opt["get_current_stats"].description) < len(base["get_current_stats"].description) / 3
