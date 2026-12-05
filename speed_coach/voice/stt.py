"""Speech-to-text backends.

  whisper-local  faster-whisper on CPU (default model base.en, int8). Offline, ~0.3-1 s for a short question.
  openai         OpenAI transcription API (gpt-4o-mini-transcribe by default).
"""

from __future__ import annotations

import io
import os
import wave
from abc import ABC, abstractmethod

import numpy as np

# Biases Whisper towards running vocabulary (it otherwise mishears "zone two", "k", "splits").
RUNNING_PROMPT = (
    "Running coach questions: pace, per kilometre, splits, zone 2, heart rate, bpm, 5k, 10k, tempo, "
    "easy run, how far, how fast, slow down, last run."
)


class STT(ABC):
    name = "stt"

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> str: ...


def to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class FasterWhisperSTT(STT):
    name = "whisper-local"

    def __init__(self, model_size: str = "base.en", device: str = "cpu", compute_type: str = "int8") -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> str:
        if sample_rate != 16_000:
            audio = _resample(audio, sample_rate, 16_000)
        segments, _ = self.model.transcribe(
            audio.astype(np.float32), language="en", beam_size=1, vad_filter=True, initial_prompt=RUNNING_PROMPT
        )
        return " ".join(s.text.strip() for s in segments).strip()


class OpenAISTT(STT):
    name = "openai"

    def __init__(self, model: str | None = None) -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or os.getenv("SPEED_COACH_STT_MODEL", "gpt-4o-mini-transcribe")

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000) -> str:
        f = io.BytesIO(to_wav_bytes(audio, sample_rate))
        f.name = "question.wav"
        r = self.client.audio.transcriptions.create(model=self.model, file=f, prompt=RUNNING_PROMPT)
        return r.text.strip()


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    n = int(len(audio) * sr_out / sr_in)
    return np.interp(np.linspace(0, len(audio), n, endpoint=False), np.arange(len(audio)), audio).astype(np.float32)


def get_stt(name: str = "whisper-local", **kw) -> STT:
    if name in ("whisper-local", "whisper", "local"):
        return FasterWhisperSTT(**kw)
    if name == "openai":
        return OpenAISTT(**kw)
    raise ValueError(f"unknown STT backend {name!r} (whisper-local | openai)")
