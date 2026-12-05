import numpy as np

from speed_coach.eval.harness import run_eval, to_markdown
from speed_coach.eval.numbers import check_grounding, extract
from speed_coach.voice.stt import STT
from speed_coach.voice.tts import TTS


def test_extract_kinds():
    ms = extract("5:42 /km for 2.5 km at 148 bpm on 2026-11-19, zone 2 (117-136)")
    kinds = [(m.kind, m.raw) for m in ms]
    assert ("clock", "5:42") in kinds and ("date", "2026-11-19") in kinds
    assert ("number", "2.5") in kinds and ("number", "136") in kinds


def test_grounding_rounding_rules():
    tools = ['{"distance_km": 2.54, "current_pace": "5:30 /km", "now_vs_then_s": -31}']
    assert check_grounding("2.5 km at 5:31 /km, 31 seconds faster", tools).score == 1.0
    assert check_grounding("2.6 km", tools).ungrounded == ["2.6"]
    assert check_grounding("finish 5k in 30 minutes", tools, "5k in 30 minutes?").score == 1.0


def test_offline_baseline_eval():
    rep = run_eval("offline", verbose=False)
    assert rep.n >= 20
    assert rep.grounding_mean == 1.0           # templates only quote tool values
    assert rep.accuracy_pass_rate >= 0.85
    assert rep.by_category["paraphrase"]["pass_rate"] < 1.0  # keyword router is brittle by design
    md = to_markdown(rep)
    assert "Numeric grounding" in md and "agent_ms" in md


class EchoSTT(STT):
    """Pretends to transcribe by returning a fixed text (no model download needed)."""

    def __init__(self):
        self.queue = []

    def transcribe(self, audio, sample_rate=16000):
        return self.queue.pop(0)


class SilentTTS(TTS):
    def speak(self, text):
        pass

    def synthesize(self, text):
        return np.zeros(1600, dtype=np.float32), 16000


def test_audio_path_reports_voice_latency():
    stt = EchoSTT()
    stt.queue = ["What's my pace right now?", "Should I slow down?"]
    rep = run_eval("offline", audio=True, stt=stt, tts=SilentTTS(), only=["pace_now", "should_slow_down"], verbose=False)
    assert rep.n == 2
    assert "voice_latency_ms" in rep.latency
    assert all(r.wer == 0.0 for r in rep.results)
