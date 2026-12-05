"""Chat-model factory.

Providers:
  openai     - ChatOpenAI       (OPENAI_API_KEY; default model gpt-4o-mini)
  anthropic  - ChatAnthropic    (ANTHROPIC_API_KEY; default claude-haiku-4-5)
  ollama     - ChatOllama       (local; default llama3.2:3b - any tool-calling model)
  offline    - OfflineCoachModel: deterministic keyword router + templates. Needs no key or
               network. Used for tests, CI and as the baseline in the evaluation harness.

All providers go through the same LangGraph tool-calling loop.
"""

from __future__ import annotations

import json
import os
import re
from itertools import count
from typing import Any, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "ollama": "llama3.2:3b",  # fits an 8 GB laptop; qwen2.5:7b is more accurate if you have 16 GB
}


class ModelUnavailable(RuntimeError):
    """Raised before a run/eval starts when the chosen model can't be used."""


def check_ollama(model: str, host: str | None = None) -> None:
    """Fail fast with a clear message instead of 26 'Coach model unavailable' answers."""
    try:
        import ollama

        client = ollama.Client(host=host) if host else ollama.Client()
        listed = client.list()
    except ImportError as e:
        raise ModelUnavailable('Ollama support isn\'t installed. Run: pip install -e ".[ollama]"') from e
    except Exception as e:
        raise ModelUnavailable(
            "Can't reach Ollama. Open the Ollama app (llama icon in the system tray) or run `ollama serve`."
        ) from e
    models = getattr(listed, "models", None) or listed.get("models", [])
    names = {getattr(m, "model", None) or m.get("model") or m.get("name") for m in models}
    names |= {n.removesuffix(":latest") for n in names if n}
    if model not in names:
        have = ", ".join(sorted(n for n in names if n and not n.endswith(":latest"))) or "none"
        raise ModelUnavailable(
            f"Ollama model '{model}' isn't downloaded (you have: {have}). "
            f"Run `ollama pull {model}`, or pick one you have with --model."
        )


def get_chat_model(provider: str = "offline", model: str | None = None, temperature: float = 0.2,
                   timeout: float = 15.0, check: bool = True) -> BaseChatModel:
    provider = provider.lower()
    model = model or os.getenv("SPEED_COACH_MODEL") or DEFAULT_MODELS.get(provider)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, timeout=timeout, max_retries=1)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, timeout=timeout, max_retries=1, max_tokens=300)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        if check:
            check_ollama(model)
        # keep_alive: keep the model loaded between questions (default unloads after 5 idle minutes,
        # and reloading costs ~20-30 s on a laptop). num_predict: spoken answers are short.
        return ChatOllama(model=model, temperature=temperature, keep_alive="1h", num_predict=120)
    if provider == "offline":
        return OfflineCoachModel()
    raise ValueError(f"unknown provider {provider!r} (openai | anthropic | ollama | offline)")


# =========================================================================== offline
_ids = count(1)

_DIST_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:k\b|km\b|kilomet)", re.I)
_TIME_RE = re.compile(r"(?:in|under|sub|within)\s*(\d+)(?::(\d{2}))?\s*(?:min|minutes|mins)?", re.I)

_HISTORY_WORDS = ("last run", "previous", "last week", "yesterday", "usual", "compared", "compare", " than ",
                  "past run", "before", "last time", "normally", "typical")
_TREND_WORDS = ("progress", "improv", "trend", "getting faster", "getting fitter", "fastest run", "best run",
                "longest run", "over the last", "these weeks", "fitter")


def route_question(q: str) -> list[tuple[str, dict[str, Any]]]:
    """Keyword intent router -> list of (tool_name, args)."""
    ql = f" {q.lower()} "
    calls: list[tuple[str, dict[str, Any]]] = []

    if any(w in ql for w in _TREND_WORDS):
        rt = next((t for t in ("easy", "tempo", "long", "interval") if t in ql), None)
        calls.append(("get_progress_trend", {"run_type": "intervals" if rt == "interval" else rt} if rt else {}))
    elif any(w in ql for w in _HISTORY_WORDS):
        calls.append(("compare_with_past_runs", {"query": q}))

    dist = _DIST_RE.search(q)
    tmatch = _TIME_RE.search(q)
    if (dist and tmatch) or ("finish" in ql or "need" in ql or "target" in ql or "goal" in ql or "on track" in ql
            or "sub" in ql or "projected" in ql) and (dist or tmatch or "goal" in ql or "on track" in ql
                                                      or "finish" in ql):
        args: dict[str, Any] = {}
        if dist:
            args["target_distance_km"] = float(dist.group(1))
        if tmatch:
            args["target_time_min"] = int(tmatch.group(1)) + (int(tmatch.group(2)) / 60 if tmatch.group(2) else 0)
        calls.append(("pace_for_goal", args))

    if "alert" in ql or "warning" in ql:
        calls.append(("get_recent_alerts", {}))
    if "split" in ql or "last k" in ql or "kilometre" in ql and "last" in ql or "slowing" in ql or "lap" in ql:
        calls.append(("get_splits", {"last_n": 3}))
    if ("zone" in ql or "slow down" in ql or "speed up" in ql or "too fast" in ql or "too hard" in ql
            or "effort" in ql or "easy enough" in ql or "push" in ql):
        calls.append(("get_heart_rate_zones", {}))

    stats_words = ("pace", "fast", "far", "distance", "how long", "time", "heart", "bpm", "how am i", "doing",
                   "speed", "status", "covered", "elapsed", "km have", "kilometres have")
    if not calls and any(w in ql for w in stats_words):
        calls.append(("get_current_stats", {}))
    return calls


def _focus(q: str) -> set[str]:
    ql = q.lower()
    f = set()
    if "pace" in ql or "fast" in ql or "speed" in ql:
        f.add("pace")
    if "how far" in ql or "distance" in ql or "covered" in ql or "km have" in ql or "kilometres" in ql:
        f.add("distance")
    if "how long" in ql or "time" in ql or "elapsed" in ql:
        f.add("time")
    if "heart" in ql or "bpm" in ql or "zone" in ql:
        f.add("hr")
    return f or {"distance", "time", "pace", "hr"}


def compose_answer(question: str, results: dict[str, dict[str, Any]]) -> str:
    """Turn tool outputs into a short spoken-style answer (2-3 sentences max)."""
    parts: list[str] = []
    if "get_current_stats" in results:
        s = results["get_current_stats"]
        f = _focus(question)
        if "distance" in f or "time" in f:
            parts.append(f"You've covered {s['distance_km']} km in {s['elapsed']}.")
        if "pace" in f:
            parts.append(f"Current pace {s['current_pace']}, average {s['avg_pace']}.")
        if "hr" in f and s.get("heart_rate_bpm"):
            parts.append(f"Heart rate {s['heart_rate_bpm']} bpm, zone {s['hr_zone']}.")
    if "get_heart_rate_zones" in results:
        z = results["get_heart_rate_zones"]
        hr, zone = z.get("heart_rate_bpm"), z.get("hr_zone")
        status = z.get("status")
        if hr is None:
            parts.append("I don't have a heart-rate reading right now.")
        elif status == "above target zone":
            parts.append(f"Ease off: heart rate {hr} bpm is above zone {z['target_zone']} "
                         f"({z['target_range_bpm']} bpm) by {z['bpm_above_target']}.")
        elif status == "below target zone":
            parts.append(f"You can pick it up a little: {hr} bpm is below zone {z['target_zone']} "
                         f"({z['target_range_bpm']} bpm).")
        elif status == "in target zone":
            parts.append(f"You're in zone {zone} at {hr} bpm, {z['bpm_headroom_to_ceiling']} below the ceiling "
                         f"of {z['target_range_bpm'].split('-')[1]}. Hold this effort.")
        else:
            parts.append(f"Heart rate {hr} bpm, zone {zone}.")
        if "time" in question.lower() and z.get("target_zone"):
            parts.append(f"{z['pct_time_in_target_zone']}% of this run has been in zone {z['target_zone']}.")
    if "get_splits" in results:
        sp = results["get_splits"]
        if sp.get("splits"):
            last = sp["splits"][-1]
            msg = f"Kilometre {last['km']} took {last['pace']}"
            if "trend" in sp:
                msg += f", {sp['trend']} ({abs(sp['last_vs_previous_s'])} seconds versus the one before)"
            parts.append(msg + ".")
        else:
            parts.append(sp.get("message", "No splits yet."))
    if "pace_for_goal" in results:
        g = results["pace_for_goal"]
        if "required_pace" in g:
            verdict = "You're on track." if g.get("on_track") else f"Speed up by {g['speed_up_by_s_per_km']} seconds per km."
            parts.append(f"You need {g['required_pace']} for the last {g['remaining_km']} km to finish "
                         f"{g['target_distance_km']:g} km in {g['target_time']}. {verdict}")
        elif "projected_finish" in g:
            parts.append(f"At this pace you'd finish {g['target_distance_km']:g} km in {g['projected_finish']}.")
        elif "projections" in g and g["projections"]:
            k, v = next(iter(g["projections"].items()))
            parts.append(f"At your average pace of {g['avg_pace']}, you'd reach {k} in {v}.")
        else:
            parts.append(g.get("message", ""))
    if "compare_with_past_runs" in results:
        c = results["compare_with_past_runs"]
        if c.get("vs_most_recent") and len(c.get("runs", [])) == 1:
            parts.append(f"At {c['current_distance_km']} km you're {c['vs_most_recent']['summary']}.")
        elif c.get("avg_comparison"):
            parts.append(c["avg_comparison"])
            if c.get("vs_most_recent"):
                parts.append(f"That's {c['vs_most_recent']['summary']}.")
        else:
            parts.append(c.get("message", "I couldn't find a comparable past run."))
    if "get_progress_trend" in results:
        t = results["get_progress_trend"]
        if t.get("runs_considered"):
            rt = "" if t["run_type"] == "all" else f"{t['run_type']} "
            parts.append(f"Your {rt}pace went from {t['first_avg_pace']} to {t['latest_avg_pace']} "
                         f"over your last {t['runs_considered']} {rt}runs, {t['direction']}.")
            if "hr_change_bpm" in t:
                parts.append(f"Average heart rate moved {t['hr_change_bpm']:+d} bpm.")
            if any(w in question.lower() for w in ("fastest", "best")):
                fr = t["fastest_run"]
                parts.append(f"Fastest was {fr['date']} at {fr['avg_pace']}.")
        else:
            parts.append(t.get("message", "No past runs stored."))
    if "get_recent_alerts" in results:
        a = results["get_recent_alerts"]
        if a.get("alerts"):
            parts.append(f"{a['count']} alert(s) so far. Latest: {a['alerts'][-1]['message']}")
        else:
            parts.append("No safety alerts so far.")
    text = " ".join(p for p in parts if p)
    return text or "I can help with your pace, distance, time, heart rate and how this run compares to past ones."


class OfflineCoachModel(BaseChatModel):
    """Deterministic, network-free stand-in for an LLM that speaks the tool-calling protocol."""

    @property
    def _llm_type(self) -> str:
        return "offline-coach"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "OfflineCoachModel":  # type: ignore[override]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Find the latest human turn and any tool results after it.
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        question = str(messages[last_human].content)
        tool_msgs = [m for m in messages[last_human + 1:] if isinstance(m, ToolMessage)]
        if not tool_msgs:
            calls = route_question(question)
            if calls:
                msg = AIMessage(
                    content="",
                    tool_calls=[{"name": n, "args": a, "id": f"call_{next(_ids)}", "type": "tool_call"} for n, a in calls],
                )
                return ChatResult(generations=[ChatGeneration(message=msg)])
        results: dict[str, dict[str, Any]] = {}
        for m in tool_msgs:
            try:
                results[m.name or ""] = json.loads(str(m.content))
            except json.JSONDecodeError:
                continue
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=compose_answer(question, results)))])
