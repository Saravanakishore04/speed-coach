"""Command-line interface.

  speed-coach run      live coaching session (simulated telemetry; text or push-to-talk voice)
  speed-coach ask      one-shot question against a simulated run state
  speed-coach history  seed / list / trend of stored runs
  speed-coach eval     run the evaluation harness
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from .history import RunHistoryStore, progress_trend
from .hr_zones import HRZones
from .telemetry import RunGoal, RunSession
from .units import fmt_duration, fmt_pace

HOME = Path(os.getenv("SPEED_COACH_HOME", Path.home() / ".speed_coach"))


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _zones(a: argparse.Namespace) -> HRZones:
    if a.age:
        return HRZones.from_age(a.age, resting_hr=a.resting_hr, method=a.zone_method)
    return HRZones(max_hr=a.max_hr, resting_hr=a.resting_hr, method=a.zone_method)


def _goal(a: argparse.Namespace) -> RunGoal:
    return RunGoal(
        run_type=a.run_type,
        target_zone=a.target_zone or None,
        target_distance_km=a.target_km,
        target_time_s=a.target_min * 60 if a.target_min else None,
    )


def _history(a: argparse.Namespace, autoseed: bool = True) -> RunHistoryStore:
    store = RunHistoryStore(path=a.history_dir)
    if autoseed and store.count() == 0:
        n = store.seed_samples()
        print(f"(history was empty - loaded {n} synthetic sample runs; `speed-coach history list` to see them)")
    return store


def _common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("runner")
    g.add_argument("--max-hr", type=int, default=195)
    g.add_argument("--resting-hr", type=int, default=60)
    g.add_argument("--age", type=int, help="derive max HR as 220 - age")
    g.add_argument("--zone-method", choices=["percent_max", "karvonen"], default="percent_max")
    g.add_argument("--run-type", default="easy", choices=["easy", "tempo", "long", "intervals", "race"])
    g.add_argument("--target-zone", type=int, default=2, help="HR zone to stay in (0 = none)")
    g.add_argument("--target-km", type=float, help="goal distance")
    g.add_argument("--target-min", type=float, help="goal finish time in minutes")
    m = p.add_argument_group("model")
    m.add_argument("--provider", default=os.getenv("SPEED_COACH_PROVIDER", "offline"),
                   choices=["offline", "openai", "anthropic", "ollama"])
    m.add_argument("--model", default=None)
    m.add_argument("--variant", default="optimized", choices=["optimized", "baseline"],
                   help="optimized: summaries + short prompt + fast path; baseline: original agent")
    p.add_argument("--history-dir", default=str(HOME / "history"))
    p.add_argument("--profile", default="easy", help="simulator profile: easy tempo intervals fade hr_spike zone_drift dropout")
    p.add_argument("--seed", type=int, default=7)


# ------------------------------------------------------------------- commands
def cmd_run(a: argparse.Namespace) -> None:
    from .agent import CoachAgent
    from .announcer import Announcer
    from .coach import RunCoach
    from .llm import get_chat_model
    from .safety import SafetyMonitor
    from .simulator import CsvReplaySource, LiveFeed, SimulatedRun
    from .tools import CoachContext
    from .voice.tts import SpeechQueue, get_tts

    zones, goal = _zones(a), _goal(a)
    session = RunSession(zones, goal)
    safety = SafetyMonitor(zones, goal)
    history = _history(a)
    base = CsvReplaySource(a.replay) if a.replay else SimulatedRun(a.profile, zones, seed=a.seed)
    source = LiveFeed(base, speed=a.speed)
    agent = CoachAgent(get_chat_model(a.provider, a.model), CoachContext(session, history, safety), variant=a.variant)
    tts_name = a.tts or ("print" if a.mode == "text" else ("windows" if sys.platform == "win32" else "pyttsx3"))
    speech = SpeechQueue(get_tts(tts_name))
    log_path = HOME / "logs" / f"session-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    coach = RunCoach(
        session, source, agent, safety,
        Announcer(every_km=a.announce_km, every_s=a.announce_min * 60 if a.announce_min else None),
        speech, history=history, log_path=log_path,
    )
    print(f"Speed Coach | provider={a.provider} | variant={a.variant} | sim profile={a.profile} x{a.speed} | goal: {goal.describe()}")
    if a.mode == "text":
        coach.run_text()
    else:
        from .voice.audio import PushToTalkRecorder
        from .voice.stt import get_stt

        print(f"loading STT backend '{a.stt}'...")
        if a.wake:
            from .voice.wake import OpenWakeWordDetector, WakeWordRecorder

            recorder = WakeWordRecorder(
                OpenWakeWordDetector(a.wake_phrase), idle=speech.idle, on_wake=lambda: print("[wake] listening..."),
            )
        else:
            recorder = PushToTalkRecorder()
        coach.run_voice(get_stt(a.stt), recorder)
    print(f"turn log: {log_path}")


def cmd_ask(a: argparse.Namespace) -> None:
    from .agent import CoachAgent
    from .llm import get_chat_model
    from .safety import SafetyMonitor
    from .simulator import SimulatedRun
    from .tools import CoachContext

    zones, goal = _zones(a), _goal(a)
    session = RunSession(zones, goal)
    safety = SafetyMonitor(zones, goal)
    for s in SimulatedRun(a.profile, zones, seed=a.seed).samples(until_s=a.at_min * 60):
        session.add_sample(s)
        safety.check(s)
    snap = session.snapshot()
    print(f"[state] {a.profile} @ {fmt_duration(snap.elapsed_s)}: {snap.distance_km:.2f} km, "
          f"pace {fmt_pace(snap.current_pace_s_per_km)} /km, HR {snap.heart_rate} (zone {snap.hr_zone})")
    agent = CoachAgent(get_chat_model(a.provider, a.model), CoachContext(session, _history(a), safety), variant=a.variant)
    for q in a.question:
        r = agent.ask(q)
        print(f"\nQ: {q}\nA: {r.answer}")
        print(f"   route={r.route} tools={r.tools_used} llm_calls={r.llm_calls} agent={r.total_ms:.0f}ms"
              + (f" error={r.error}" if r.error else ""))
        if a.speak:
            from .units import to_speech
            from .voice.tts import get_tts

            get_tts(a.tts or "pyttsx3").speak(to_speech(r.answer))


def cmd_history(a: argparse.Namespace) -> None:
    store = _history(a, autoseed=False)
    if a.action == "seed":
        print(f"seeded {store.seed_samples()} sample runs -> {store.count()} total")
    elif a.action == "list":
        for r in store.all_runs():
            print(f"{r.date}  {r.run_type:<9} {r.distance_km:5.2f} km  {fmt_duration(r.duration_s):>8}  "
                  f"{fmt_pace(r.avg_pace_s_per_km)} /km  HR {r.avg_hr or '-':>5}  {r.notes}")
    elif a.action == "trend":
        print(json.dumps(progress_trend(store, a.type), indent=2))
    elif a.action == "search":
        for r, sim in store.search(a.query or "easy run", n=5):
            print(f"{sim:.3f}  {r.to_document()}")
    elif a.action == "clear":
        import shutil

        shutil.rmtree(a.history_dir, ignore_errors=True)
        print("history cleared")


def cmd_eval(a: argparse.Namespace) -> None:
    from .eval.harness import DEFAULT_SCENARIOS, run_eval, to_markdown, write_reports

    rep = run_eval(
        provider=a.provider, model=a.model, scenarios_path=a.scenarios or DEFAULT_SCENARIOS,
        audio=a.audio, stt_name=a.stt, tts_name=a.tts or "pyttsx3", judge_provider=a.judge,
        only=a.only.split(",") if a.only else None, variant=a.variant,
    )
    jp, mp = write_reports(rep, a.out)
    print("\n" + to_markdown(rep).split("## Scenarios")[0])
    print(f"reports: {jp}\n         {mp}")
    if a.fail_under is not None and rep.accuracy_pass_rate < a.fail_under:
        sys.exit(1)


def cmd_compare(a: argparse.Namespace) -> None:
    """Run the same eval twice (baseline, optimized) with one model and write a side-by-side table."""
    from .eval.harness import DEFAULT_SCENARIOS, compare_markdown, run_eval, write_reports
    from .llm import get_chat_model

    llm = get_chat_model(a.provider, a.model)  # load once, reuse for both runs
    kw = dict(provider=a.provider, model=a.model, scenarios_path=a.scenarios or DEFAULT_SCENARIOS,
              only=a.only.split(",") if a.only else None, llm=llm)
    print("=== baseline ===")
    base = run_eval(variant="baseline", **kw)
    print("\n=== optimized ===")
    opt = run_eval(variant="optimized", **kw)
    write_reports(base, a.out)
    write_reports(opt, a.out)
    md = compare_markdown(base, opt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"compare-{a.provider}-{datetime.now():%Y%m%d-%H%M%S}.md"
    path.write_text(md, encoding="utf-8")
    print("\n" + md.split("## Per scenario")[0])
    print(f"comparison: {path}")


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="speed-coach", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="live coaching session")
    _common(r)
    r.add_argument("--mode", choices=["text", "voice"], default="text")
    r.add_argument("--speed", type=float, default=10.0, help="simulation speed-up (1 = real time)")
    r.add_argument("--replay", help="CSV (t,distance_m,hr) to replay instead of the simulator")
    r.add_argument("--wake", action="store_true", help="voice mode: start on a wake phrase instead of Enter")
    r.add_argument("--wake-phrase", default="hey_jarvis", help="openWakeWord model name (built-in: alexa, hey_jarvis, hey_mycroft, hey_marvin)")
    r.add_argument("--stt", default="whisper-local", choices=["whisper-local", "openai"])
    r.add_argument("--tts", default=None, choices=["windows", "pyttsx3", "openai", "print"])
    r.add_argument("--announce-km", type=float, default=1.0)
    r.add_argument("--announce-min", type=float, default=None)
    r.set_defaults(func=cmd_run)

    q = sub.add_parser("ask", help="ask questions against a simulated run state")
    _common(q)
    q.add_argument("question", nargs="+")
    q.add_argument("--at-min", type=float, default=20)
    q.add_argument("--speak", action="store_true")
    q.add_argument("--tts", default=None, choices=["windows", "pyttsx3", "openai", "print"])
    q.set_defaults(func=cmd_ask)

    h = sub.add_parser("history", help="manage stored runs")
    h.add_argument("action", choices=["seed", "list", "trend", "search", "clear"])
    h.add_argument("--type", default=None)
    h.add_argument("--query", default=None)
    h.add_argument("--history-dir", default=str(HOME / "history"))
    h.set_defaults(func=cmd_history)

    e = sub.add_parser("eval", help="evaluation harness")
    e.add_argument("--provider", default=os.getenv("SPEED_COACH_PROVIDER", "offline"),
                   choices=["offline", "openai", "anthropic", "ollama"])
    e.add_argument("--model", default=None)
    e.add_argument("--scenarios", default=None)
    e.add_argument("--only", default=None, help="comma-separated scenario ids")
    e.add_argument("--audio", action="store_true", help="include TTS->STT round trip and voice latency")
    e.add_argument("--stt", default="whisper-local", choices=["whisper-local", "openai"])
    e.add_argument("--tts", default=None, choices=["pyttsx3", "openai"])
    e.add_argument("--judge", default=None, choices=["openai", "anthropic", "ollama"], help="add LLM-as-judge score")
    e.add_argument("--out", default="eval/reports")
    e.add_argument("--fail-under", type=float, default=None, help="exit 1 if pass rate is below this (CI)")
    e.add_argument("--variant", default="optimized", choices=["optimized", "baseline"])
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("compare", help="baseline vs optimized agent on the same model")
    c.add_argument("--provider", default=os.getenv("SPEED_COACH_PROVIDER", "offline"),
                   choices=["offline", "openai", "anthropic", "ollama"])
    c.add_argument("--model", default=None)
    c.add_argument("--scenarios", default=None)
    c.add_argument("--only", default=None)
    c.add_argument("--out", default="eval/reports")
    c.set_defaults(func=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> None:
    from .llm import ModelUnavailable

    # Windows consoles default to cp1252, which can't print symbols like the speaker icon.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    _load_dotenv()
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        a.func(a)
    except ModelUnavailable as e:
        print(f"\n[model problem] {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()