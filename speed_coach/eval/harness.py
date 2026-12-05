"""Evaluation harness.

For every scenario:
  1. Rebuild a deterministic run state (simulator profile stopped at minute N, seeded history).
  2. Optionally speak the question with TTS and transcribe it with STT (--audio), so the
     agent receives the *transcribed* text, exactly like a real run.
  3. Ask the LangGraph agent; capture answer + tool trace + timings.
  4. Score:
       answer accuracy   - expected facts (recomputed from raw telemetry) present in the answer,
                           expected tools called, required keywords present
       numeric grounding - share of numbers in the answer traceable to tool outputs / question
       latency           - agent (LLM + tools), and with --audio STT + TTS -> voice response latency
  5. Write JSON + Markdown reports.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ..agent import CoachAgent
from ..history import HashingEmbedder, RunHistoryStore
from ..hr_zones import HRZones
from ..llm import ModelUnavailable, get_chat_model
from ..safety import SafetyMonitor
from ..simulator import SimulatedRun
from ..telemetry import RunGoal, RunSession
from ..tools import CoachContext
from .facts import FactEnv, expected_fact
from .numbers import check_grounding, extract

DEFAULT_SCENARIOS = Path(__file__).resolve().parents[2] / "eval" / "scenarios.yaml"
RUN_DATE = datetime(2026, 11, 26, 7, 0)


@dataclass
class ScenarioResult:
    id: str
    category: str
    question: str
    heard: str                       # what the agent received (== question unless --audio)
    answer: str
    tools: list[str]
    checks: dict[str, bool]
    accuracy: float
    passed: bool
    grounding: float
    ungrounded: list[str]
    numbers_in_answer: int
    agent_ms: float
    llm_ms: float
    llm_calls: int
    stt_ms: float | None = None
    tts_ms: float | None = None
    voice_latency_ms: float | None = None
    wer: float | None = None
    judge: float | None = None
    error: str | None = None
    route: str = "llm"


@dataclass
class EvalReport:
    provider: str
    model: str | None
    audio: bool
    variant: str
    n: int
    accuracy_pass_rate: float
    accuracy_mean: float
    grounding_mean: float
    answers_fully_grounded: float
    latency: dict[str, dict[str, float]]
    by_category: dict[str, dict[str, float]]
    results: list[ScenarioResult] = field(default_factory=list)
    judge_mean: float | None = None
    cold_start_ms: float | None = None   # first model call (loading the model), excluded from latency stats
    fast_path_share: float = 0.0         # share of questions answered without an LLM call
    errors: int = 0                      # answers that fell back because the model failed


# ------------------------------------------------------------------- building
def build_state(sc: dict[str, Any], history: RunHistoryStore, zones: HRZones):
    st = sc.get("state", {})
    g = st.get("goal", {})
    goal = RunGoal(
        run_type=g.get("run_type", "easy"),
        target_zone=g.get("target_zone", 2),
        target_distance_km=g.get("target_distance_km"),
        target_time_s=g["target_time_min"] * 60 if g.get("target_time_min") else None,
    )
    session = RunSession(zones, goal, started_at=RUN_DATE)
    safety = SafetyMonitor(zones, goal)
    sim = SimulatedRun(st.get("profile", "easy"), zones, seed=st.get("seed", 7))
    for s in sim.samples(until_s=st.get("at_min", 20) * 60):
        session.add_sample(s)
        safety.check(s)
    return session, safety


def _wer(ref: str, hyp: str) -> float:
    r = re.findall(r"[a-z0-9']+", ref.lower())
    h = re.findall(r"[a-z0-9']+", hyp.lower())
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _lat_stats(xs: list[float]) -> dict[str, float]:
    return {
        "p50": round(_pct(xs, 0.5), 1),
        "p95": round(_pct(xs, 0.95), 1),
        "max": round(max(xs), 1) if xs else float("nan"),
        "mean": round(statistics.fmean(xs), 1) if xs else float("nan"),
    }


# -------------------------------------------------------------------- judging
JUDGE_PROMPT = """You grade a running coach's spoken answer.
Question: {q}
Tool data the coach had: {data}
Answer: {a}
Score 1-5: 5 = correct, directly answers, numbers match the data, concise enough to hear while running;
1 = wrong or unhelpful. Reply with only the digit."""


def judge_answer(judge_llm, q: str, a: str, tool_outputs: list[str]) -> float | None:
    try:
        msg = judge_llm.invoke(JUDGE_PROMPT.format(q=q, a=a, data=" | ".join(tool_outputs)[:4000]))
        m = re.search(r"[1-5]", str(msg.content))
        return float(m.group()) if m else None
    except Exception:
        return None


# ------------------------------------------------------------------------ run
def run_eval(
    provider: str = "offline",
    model: str | None = None,
    scenarios_path: Path | str = DEFAULT_SCENARIOS,
    audio: bool = False,
    stt_name: str = "whisper-local",
    tts_name: str = "pyttsx3",
    judge_provider: str | None = None,
    only: list[str] | None = None,
    verbose: bool = True,
    llm=None,
    stt=None,
    tts=None,
    variant: str = "optimized",
) -> EvalReport:
    spec = yaml.safe_load(Path(scenarios_path).read_text(encoding="utf-8"))
    zones = HRZones(**spec.get("zones", {}))
    history = RunHistoryStore(embedder=HashingEmbedder())  # deterministic retrieval for eval
    history.seed_samples()
    llm = llm or get_chat_model(provider, model)
    # Warm-up: load the model once so cold start isn't mixed into per-question latency, and stop early
    # with one clear error if the model can't answer at all.
    t0 = time.perf_counter()
    try:
        llm.invoke("Reply with the word OK.")
    except Exception as e:
        raise ModelUnavailable(f"The {provider} model failed its warm-up call: {e}") from e
    cold_start_ms = (time.perf_counter() - t0) * 1000
    if verbose:
        print(f"model warm-up (cold start): {cold_start_ms:.0f} ms | variant: {variant}")
    judge_llm = get_chat_model(judge_provider) if judge_provider else None
    if audio:
        from ..voice import get_stt, get_tts

        stt = stt or get_stt(stt_name)
        tts = tts or get_tts(tts_name)

    results: list[ScenarioResult] = []
    for sc in spec["scenarios"]:
        if only and sc["id"] not in only:
            continue
        session, safety = build_state(sc, history, zones)
        ctx = CoachContext(session, history, safety, today=RUN_DATE.date().isoformat())
        agent = CoachAgent(llm, ctx, variant=variant)
        for prior in sc.get("prior_turns", []):
            agent.ask(prior)

        question = sc["question"]
        heard, stt_ms, wer = question, None, None
        if audio and stt and tts:
            from ..units import to_speech

            synth = tts.synthesize(to_speech(question))
            if synth is not None:
                q_audio, sr = synth
                t0 = time.perf_counter()
                heard = stt.transcribe(q_audio, sr)
                stt_ms = (time.perf_counter() - t0) * 1000
                wer = _wer(question, heard)

        res = agent.ask(heard)
        tts_ms = None
        if audio and tts:
            t0 = time.perf_counter()
            from ..units import to_speech

            tts.synthesize(to_speech(res.answer))
            tts_ms = (time.perf_counter() - t0) * 1000

        # ---- accuracy checks
        env = FactEnv(session, history, safety, ctx.today_iso())
        mentions = extract(res.answer)
        checks: dict[str, bool] = {}
        exp = sc.get("expect", {})
        for f in exp.get("facts", []):
            e = expected_fact(env, f)
            checks[f"fact:{e.name}"] = e.matched_by(mentions)
        if exp.get("tools_any"):
            checks["tools"] = any(t in res.tools_used for t in exp["tools_any"])
        if exp.get("keywords_any"):
            checks["keywords"] = any(k.lower() in res.answer.lower() for k in exp["keywords_any"])
        if exp.get("keywords_none"):
            checks["no_bad_keywords"] = not any(k.lower() in res.answer.lower() for k in exp["keywords_none"])
        if exp.get("no_numbers"):
            checks["no_numbers"] = len(mentions) == 0
        if exp.get("max_words"):
            checks["concise"] = len(res.answer.split()) <= exp["max_words"]
        acc = sum(checks.values()) / len(checks) if checks else 1.0

        g = check_grounding(res.answer, [t.output for t in res.tool_calls], heard)
        judge = judge_answer(judge_llm, heard, res.answer, [t.output for t in res.tool_calls]) if judge_llm else None
        voice = None
        if stt_ms is not None and tts_ms is not None:
            voice = stt_ms + res.total_ms + tts_ms

        r = ScenarioResult(
            id=sc["id"],
            category=sc.get("category", "general"),
            question=question,
            heard=heard,
            answer=res.answer,
            tools=res.tools_used,
            checks=checks,
            accuracy=round(acc, 3),
            passed=all(checks.values()),
            grounding=round(g.score, 3),
            ungrounded=g.ungrounded,
            numbers_in_answer=g.total,
            agent_ms=res.total_ms,
            llm_ms=res.llm_ms,
            llm_calls=res.llm_calls,
            stt_ms=round(stt_ms, 1) if stt_ms is not None else None,
            tts_ms=round(tts_ms, 1) if tts_ms is not None else None,
            voice_latency_ms=round(voice, 1) if voice is not None else None,
            wer=round(wer, 3) if wer is not None else None,
            judge=judge,
            error=res.error,
            route=res.route,
        )
        results.append(r)
        if verbose:
            mark = "PASS" if r.passed else "FAIL"
            print(f"[{mark}] {r.id:<22} {r.route:<4} acc={r.accuracy:.2f} ground={r.grounding:.2f} "
                  f"{r.agent_ms:8.1f}ms  {r.answer}")
            failed = [k for k, v in r.checks.items() if not v]
            if failed or r.ungrounded:
                print(f"        failed={failed} ungrounded={r.ungrounded}")

    rep = summarize(results, provider, model or getattr(llm, "model_name", None) or getattr(llm, "model", None),
                    audio, variant)
    rep.cold_start_ms = round(cold_start_ms, 1)
    return rep


def summarize(results: list[ScenarioResult], provider: str, model: str | None, audio: bool,
              variant: str = "optimized") -> EvalReport:
    n = len(results) or 1
    lat: dict[str, dict[str, float]] = {
        "agent_ms": _lat_stats([r.agent_ms for r in results]),
        "llm_ms": _lat_stats([r.llm_ms for r in results]),
    }
    for route in ("fast", "llm"):
        xs = [r.agent_ms for r in results if r.route == route]
        if xs:
            lat[f"agent_ms ({route} route)"] = _lat_stats(xs)
    if any(r.voice_latency_ms is not None for r in results):
        lat["stt_ms"] = _lat_stats([r.stt_ms for r in results if r.stt_ms is not None])
        lat["tts_ms"] = _lat_stats([r.tts_ms for r in results if r.tts_ms is not None])
        lat["voice_latency_ms"] = _lat_stats([r.voice_latency_ms for r in results if r.voice_latency_ms is not None])
    cats: dict[str, dict[str, float]] = {}
    for c in sorted({r.category for r in results}):
        rs = [r for r in results if r.category == c]
        cats[c] = {
            "n": len(rs),
            "pass_rate": round(sum(r.passed for r in rs) / len(rs), 3),
            "grounding": round(statistics.fmean(r.grounding for r in rs), 3),
        }
    judged = [r.judge for r in results if r.judge is not None]
    return EvalReport(
        provider=provider,
        model=str(model) if model else None,
        audio=audio,
        variant=variant,
        n=len(results),
        accuracy_pass_rate=round(sum(r.passed for r in results) / n, 3),
        accuracy_mean=round(sum(r.accuracy for r in results) / n, 3),
        grounding_mean=round(sum(r.grounding for r in results) / n, 3),
        answers_fully_grounded=round(sum(r.grounding == 1.0 for r in results) / n, 3),
        latency=lat,
        by_category=cats,
        results=results,
        judge_mean=round(statistics.fmean(judged), 2) if judged else None,
        fast_path_share=round(sum(r.route == "fast" for r in results) / n, 3),
        errors=sum(r.error is not None for r in results),
    )


# --------------------------------------------------------------------- report
def write_reports(rep: EvalReport, out_dir: Path | str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"eval-{rep.provider}-{rep.variant}-{stamp}"
    jp, mp = out / f"{base}.json", out / f"{base}.md"
    jp.write_text(json.dumps(asdict(rep), indent=2, ensure_ascii=False), encoding="utf-8")
    mp.write_text(to_markdown(rep), encoding="utf-8")
    return jp, mp


def to_markdown(rep: EvalReport) -> str:
    L = [
        f"# Speed Coach evaluation - {rep.provider}" + (f" ({rep.model})" if rep.model else "") + f", {rep.variant}",
        "",
        f"Scenarios: **{rep.n}** | variant: **{rep.variant}** | audio pipeline: **{'on' if rep.audio else 'off'}**"
        + (f" | model cold start: **{rep.cold_start_ms / 1000:.1f} s**" if rep.cold_start_ms else ""),
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer accuracy (scenarios fully correct) | {rep.accuracy_pass_rate:.0%} |",
        f"| Answer accuracy (mean check score) | {rep.accuracy_mean:.0%} |",
        f"| Numeric grounding (mean share of grounded numbers) | {rep.grounding_mean:.0%} |",
        f"| Answers with zero ungrounded numbers | {rep.answers_fully_grounded:.0%} |",
        f"| Answered by fast path (no LLM call) | {rep.fast_path_share:.0%} |",
        f"| Model failures (fallback answers) | {rep.errors} |",
    ]
    if rep.judge_mean is not None:
        L.append(f"| LLM judge (1-5) | {rep.judge_mean} |")
    L += ["", "## Latency (ms)", "", "| Stage | p50 | p95 | max |", "|---|---|---|---|"]
    for k, v in rep.latency.items():
        L.append(f"| {k} | {v['p50']} | {v['p95']} | {v['max']} |")
    L += ["", "## By category", "", "| Category | n | pass rate | grounding |", "|---|---|---|---|"]
    for c, v in rep.by_category.items():
        L.append(f"| {c} | {int(v['n'])} | {v['pass_rate']:.0%} | {v['grounding']:.0%} |")
    L += ["", "## Scenarios", "", "| id | pass | route | grounding | ms | answer |", "|---|---|---|---|---|---|"]
    for r in rep.results:
        ans = r.answer.replace("|", "/")
        L.append(f"| {r.id} | {'✅' if r.passed else '❌'} | {r.route} | {r.grounding:.0%} | {r.agent_ms:.0f} | {ans} |")
    fails = [r for r in rep.results if not r.passed or r.ungrounded]
    if fails:
        L += ["", "## Failures", ""]
        for r in fails:
            bad = [k for k, v in r.checks.items() if not v]
            L.append(f"- **{r.id}**: failed checks {bad}; ungrounded numbers {r.ungrounded}; heard: _{r.heard}_")
    return "\n".join(L) + "\n"


# -------------------------------------------------------------------- compare
def compare_markdown(base: EvalReport, opt: EvalReport) -> str:
    def row(name: str, b: str, o: str) -> str:
        return f"| {name} | {b} | {o} |"

    bl, ol = base.latency, opt.latency
    L = [
        f"# Baseline vs optimized - {opt.provider}" + (f" ({opt.model})" if opt.model else ""),
        "",
        f"{opt.n} scenarios, same model, same questions. Only the agent variant changes.",
        "",
        "| Metric | Baseline | Optimized |",
        "|---|---|---|",
        row("Answer accuracy (pass rate)", f"{base.accuracy_pass_rate:.0%}", f"{opt.accuracy_pass_rate:.0%}"),
        row("Answer accuracy (mean check score)", f"{base.accuracy_mean:.0%}", f"{opt.accuracy_mean:.0%}"),
        row("Numeric grounding", f"{base.grounding_mean:.0%}", f"{opt.grounding_mean:.0%}"),
        row("Answers with zero ungrounded numbers", f"{base.answers_fully_grounded:.0%}", f"{opt.answers_fully_grounded:.0%}"),
        row("Agent latency p50", f"{bl['agent_ms']['p50'] / 1000:.2f} s", f"{ol['agent_ms']['p50'] / 1000:.2f} s"),
        row("Agent latency p95", f"{bl['agent_ms']['p95'] / 1000:.2f} s", f"{ol['agent_ms']['p95'] / 1000:.2f} s"),
        row("LLM calls per question (mean)",
            f"{statistics.fmean(r.llm_calls for r in base.results):.2f}",
            f"{statistics.fmean(r.llm_calls for r in opt.results):.2f}"),
        row("Answered without an LLM call", f"{base.fast_path_share:.0%}", f"{opt.fast_path_share:.0%}"),
        row("Model failures", str(base.errors), str(opt.errors)),
        "",
        "## Per scenario",
        "",
        "| id | baseline | optimized | baseline s | optimized s |",
        "|---|---|---|---|---|",
    ]
    for b, o in zip(base.results, opt.results):
        L.append(f"| {b.id} | {'✅' if b.passed else '❌'} | {'✅' if o.passed else '❌'} ({o.route}) | "
                 f"{b.agent_ms / 1000:.2f} | {o.agent_ms / 1000:.2f} |")
    return "\n".join(L) + "\n"
