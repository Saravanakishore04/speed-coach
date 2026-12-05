"""Text-to-speech backends + a priority speech queue.

  windows  Windows built-in voices via PowerShell, played with sounddevice. Offline; default on Windows.
  pyttsx3  offline system voices (espeak / SAPI5 / NSSpeech). Zero network, instant start.
  openai   OpenAI TTS (gpt-4o-mini-tts), streamed as 24 kHz PCM. Nicer voice, needs network.
  print    prints instead of speaking (text mode / tests).

SpeechQueue orders utterances so safety alerts jump ahead of answers, and answers
jump ahead of routine announcements; stale announcements are dropped.
"""

from __future__ import annotations

import itertools
import logging
import os
import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..units import to_speech

log = logging.getLogger(__name__)


class TTS(ABC):
    name = "tts"

    @abstractmethod
    def speak(self, text: str) -> None:
        """Speak `text` (blocking until playback finishes)."""

    def synthesize(self, text: str) -> tuple[np.ndarray, int] | None:
        """Return (audio, sample_rate) without playing, if the backend supports it."""
        return None


class PrintTTS(TTS):
    name = "print"

    def __init__(self, printer: Callable[[str], None] = print) -> None:
        self.printer = printer

    def speak(self, text: str) -> None:
        self.printer(f"🔊 {text}")


class Pyttsx3TTS(TTS):
    name = "pyttsx3"

    def __init__(self, rate: int = 185, voice: str | None = None) -> None:
        import pyttsx3

        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)
        if voice:
            self.engine.setProperty("voice", voice)
        self._lock = threading.Lock()

    def speak(self, text: str) -> None:
        with self._lock:
            self.engine.say(text)
            self.engine.runAndWait()

    def synthesize(self, text: str) -> tuple[np.ndarray, int] | None:
        import tempfile
        import wave

        # Close the temp file before the engine writes to it (Windows won't share an open file).
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with self._lock:
            self.engine.save_to_file(text, path)
            self.engine.runAndWait()
        with wave.open(path, "rb") as w:
            sr = w.getframerate()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        os.unlink(path)
        return data, sr


class WindowsSpeechTTS(TTS):
    """Windows' built-in voices (System.Speech), synthesized in a separate PowerShell process.

    We generate a WAV there and play it ourselves with sounddevice. This avoids pyttsx3's
    habit of going silent after the first sentence when used from a background thread, and
    the short silent lead-in stops Bluetooth earbuds from clipping the first syllable.
    """

    name = "windows"
    LEAD_IN_S = 0.3

    _SCRIPT = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$s.SetOutputToWaveFile($env:SC_WAV);"
        "$s.Speak($env:SC_TEXT);"
        "$s.Dispose()"
    )

    def __init__(self, lead_in_s: float | None = None) -> None:
        import shutil

        if shutil.which("powershell") is None:
            raise RuntimeError("WindowsSpeechTTS needs Windows PowerShell; use --tts pyttsx3 or openai instead")
        self.lead_in_s = self.LEAD_IN_S if lead_in_s is None else lead_in_s
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        import subprocess
        import tempfile
        import wave

        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            env = dict(os.environ, SC_TEXT=text, SC_WAV=path)
            subprocess.run(["powershell", "-NoProfile", "-Command", self._SCRIPT], env=env, check=True)
            with wave.open(path, "rb") as w:
                sr, channels = w.getframerate(), w.getnchannels()
                data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        finally:
            os.unlink(path)
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return data, sr

    def speak(self, text: str) -> None:
        from .audio import play_pcm

        with self._lock:
            audio, sr = self.synthesize(text)
            lead = np.zeros(int(sr * self.lead_in_s), dtype=np.float32)
            play_pcm(np.concatenate([lead, audio]), sr)


class OpenAITTS(TTS):
    name = "openai"
    SAMPLE_RATE = 24_000

    def __init__(self, model: str | None = None, voice: str = "alloy") -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or os.getenv("SPEED_COACH_TTS_MODEL", "gpt-4o-mini-tts")
        self.voice = voice

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        r = self.client.audio.speech.create(
            model=self.model,
            voice=self.voice,
            input=text,
            response_format="pcm",
            instructions="Upbeat, clear running coach. Short and calm.",
        )
        pcm = np.frombuffer(r.content, dtype=np.int16).astype(np.float32) / 32768
        return pcm, self.SAMPLE_RATE

    def speak(self, text: str) -> None:
        from .audio import play_pcm

        audio, sr = self.synthesize(text)
        play_pcm(audio, sr)


def get_tts(name: str = "pyttsx3", **kw) -> TTS:
    if name == "pyttsx3":
        return Pyttsx3TTS(**kw)
    if name == "windows":
        return WindowsSpeechTTS(**kw)
    if name == "openai":
        return OpenAITTS(**kw)
    if name in ("print", "none", "text"):
        return PrintTTS(**kw)
    raise ValueError(f"unknown TTS backend {name!r} (windows | pyttsx3 | openai | print)")


# ---------------------------------------------------------------- speech queue
SAFETY, ANSWER, ANNOUNCE = 0, 1, 2
_KIND_NAMES = {SAFETY: "safety", ANSWER: "answer", ANNOUNCE: "announce"}


@dataclass(order=True)
class _Utterance:
    priority: int
    seq: int
    text: str = field(compare=False)
    enqueued: float = field(compare=False)
    on_start: Callable[[float], None] | None = field(default=None, compare=False)


class SpeechQueue:
    def __init__(self, tts: TTS, announce_max_age_s: float = 20.0, speechify: bool = True) -> None:
        self.tts = tts
        self.announce_max_age_s = announce_max_age_s
        self.speechify = speechify
        self._q: queue.PriorityQueue[_Utterance] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="speech", daemon=True)
        self.log: list[dict] = []
        self.idle = threading.Event()
        self.idle.set()

    def start(self) -> "SpeechQueue":
        self._thread.start()
        return self

    def say(self, text: str, priority: int = ANNOUNCE, on_start: Callable[[float], None] | None = None) -> None:
        self.idle.clear()
        self._q.put(_Utterance(priority, next(self._seq), text, time.perf_counter(), on_start))

    def stop(self, drain: bool = True, timeout: float = 30.0) -> None:
        if drain:
            end = time.time() + timeout
            while not self._q.empty() and time.time() < end:
                time.sleep(0.05)
            self.idle.wait(timeout=max(0.0, end - time.time()))
        self._stop.set()
        self._thread.join(timeout=2)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                u = self._q.get(timeout=0.1)
            except queue.Empty:
                self.idle.set()
                continue
            age = time.perf_counter() - u.enqueued
            if u.priority == ANNOUNCE and age > self.announce_max_age_s:
                self.log.append({"kind": "announce", "dropped": True, "text": u.text, "age_s": round(age, 1)})
                continue
            started = time.perf_counter()
            if u.on_start:
                u.on_start(started)
            try:
                self.tts.speak(to_speech(u.text) if self.speechify else u.text)
            except Exception as e:  # never let a TTS failure kill the queue
                log.error("TTS failed: %s", e)
            self.log.append({"kind": _KIND_NAMES[u.priority], "text": u.text, "queue_wait_ms": round(age * 1000)})
            if self._q.empty():
                self.idle.set()