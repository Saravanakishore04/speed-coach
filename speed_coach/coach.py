r"""Run-time orchestrator: telemetry thread + announcements + safety + push-to-talk Q&A.

    telemetry source --> RunSession --> SafetyMonitor ---(SAFETY)----\
                               \-----> Announcer ------(ANNOUNCE)---> SpeechQueue -> TTS -> headphones
    push-to-talk -> STT -> CoachAgent (LangGraph + tools) --(ANSWER)-/
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .agent import AgentResult, CoachAgent
from .announcer import Announcer
from .history import RunHistoryStore, RunSummary
from .safety import SafetyMonitor
from .simulator import TelemetrySource
from .telemetry import RunSession
from .voice.tts import ANNOUNCE, ANSWER, SAFETY, SpeechQueue

log = logging.getLogger(__name__)


@dataclass
class TurnLog:
    question: str
    answer: str
    tools: list[str]
    stt_ms: float
    agent_ms: float
    llm_ms: float
    llm_calls: int
    response_latency_ms: float | None = None  # end of user speech -> coach starts speaking
    error: str | None = None


class RunCoach:
    def __init__(
        self,
        session: RunSession,
        source: TelemetrySource,
        agent: CoachAgent,
        safety: SafetyMonitor,
        announcer: Announcer,
        speech: SpeechQueue,
        history: RunHistoryStore | None = None,
        log_path: Path | None = None,
        echo: Callable[[str], None] = print,
    ) -> None:
        self.session = session
        self.source = source
        self.agent = agent
        self.safety = safety
        self.announcer = announcer
        self.speech = speech
        self.history = history
        self.log_path = log_path
        self.echo = echo
        self.turns: list[TurnLog] = []
        self._stop = threading.Event()
        self.run_done = threading.Event()
        self._thread = threading.Thread(target=self._telemetry_loop, name="telemetry", daemon=True)

    # --------------------------------------------------------------- telemetry
    def start(self) -> None:
        self.speech.start()
        self.speech.say(f"Starting your {self.session.goal.describe()}. Press to talk any time.", ANNOUNCE)
        self._thread.start()

    def _telemetry_loop(self) -> None:
        try:
            for s in self.source.samples():
                if self._stop.is_set():
                    break
                new_splits = self.session.add_sample(s)
                for alert in self.safety.check(s):
                    self.speech.say(alert.message, SAFETY)
                for msg in self.announcer.check(self.session.snapshot(), new_splits):
                    self.speech.say(msg, ANNOUNCE)
        finally:
            self.run_done.set()

    # --------------------------------------------------------------------- Q&A
    def handle_question(self, text: str, released_at: float | None = None, stt_ms: float = 0.0) -> AgentResult:
        released_at = released_at or time.perf_counter()
        result = self.agent.ask(text)
        turn = TurnLog(
            question=text,
            answer=result.answer,
            tools=result.tools_used,
            stt_ms=round(stt_ms, 1),
            agent_ms=result.total_ms,
            llm_ms=result.llm_ms,
            llm_calls=result.llm_calls,
            error=result.error,
        )
        started = threading.Event()

        def on_start(t: float) -> None:
            turn.response_latency_ms = round((t - released_at) * 1000, 1)
            started.set()

        self.speech.say(result.answer, ANSWER, on_start=on_start)
        started.wait(timeout=30)
        self.turns.append(turn)
        self._log_turn(turn)
        return result

    def _log_turn(self, turn: TurnLog) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(turn.__dict__, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------- modes
    def run_text(self, read: Callable[[str], str] = input) -> None:
        """Type questions instead of speaking them (development / no microphone)."""
        self.start()
        self.echo("Type a question and press Enter ('q' to finish the run).")
        while not self.run_done.is_set():
            try:
                q = read("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("q", "quit", "exit", "stop"):
                break
            if q:
                self.handle_question(q)
        self.finish()

    def run_voice(self, stt, recorder) -> None:
        """Push-to-talk loop: Enter to start talking, Enter to stop."""
        self.start()
        keyboard = getattr(recorder, "needs_keyboard", True)
        if keyboard:
            self.echo("Push-to-talk: press Enter, ask your question, press Enter again. Ctrl+C to finish.")
            triggers = dict(wait_start=lambda: input("[Enter] to talk "), wait_stop=lambda: input("🎙  listening... [Enter] to send "))
        else:
            self.echo("Hands-free: say the wake phrase, then ask your question. Ctrl+C to finish.")
            triggers = {}  # the wake-word recorder decides when to start and stop
        try:
            while not self.run_done.is_set():
                audio, released = recorder.record(**triggers)
                if audio.size < recorder.sample_rate * 0.3:
                    continue
                t0 = time.perf_counter()
                text = stt.transcribe(audio, recorder.sample_rate)
                stt_ms = (time.perf_counter() - t0) * 1000
                self.echo(f"you said: {text!r} ({stt_ms:.0f} ms)")
                if text:
                    self.handle_question(text, released_at=released, stt_ms=stt_ms)
        except KeyboardInterrupt:
            pass
        self.finish()

    # ------------------------------------------------------------------ finish
    def finish(self, save: bool = True, notes: str = "") -> RunSummary:
        self._stop.set()
        self._thread.join(timeout=2)
        summary = RunSummary.from_session(self.session, notes=notes)
        self.speech.say(
            f"Run complete. {summary.distance_km:.2f} km in "
            f"{int(summary.duration_s // 60)}:{int(summary.duration_s % 60):02d}.",
            ANNOUNCE,
        )
        self.speech.stop(drain=True)
        if save and self.history is not None and summary.distance_km >= 0.5:
            self.history.add_run(summary)
            self.echo(f"Saved run {summary.run_id} to history ({self.history.count()} runs).")
        if self.turns:
            lat = [t.response_latency_ms for t in self.turns if t.response_latency_ms is not None]
            if lat:
                self.echo(f"Voice response latency: median {sorted(lat)[len(lat) // 2]:.0f} ms over {len(lat)} questions")
        return summary


__all__ = ["RunCoach", "TurnLog", "SAFETY", "ANSWER", "ANNOUNCE"]