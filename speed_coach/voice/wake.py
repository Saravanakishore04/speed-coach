"""Hands-free recorder: say a wake phrase, ask your question, stop talking.

Same record() signature as PushToTalkRecorder, so RunCoach.run_voice, STT, the agent
and TTS do not change. Needs:  pip install openwakeword sounddevice
First run once:  python -c "import openwakeword; openwakeword.utils.download_models()"
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Iterable, Iterator

import numpy as np

SAMPLE_RATE = 16_000
FRAME = 1280  # 80 ms at 16 kHz: the chunk size openWakeWord expects


class OpenWakeWordDetector:
    """Wraps openWakeWord: feed 80 ms int16 frames, get a 0..1 score back."""

    def __init__(self, phrase: str = "hey_jarvis") -> None:
        from openwakeword.model import Model  # optional dependency

        self.model = Model(wakeword_models=[phrase], inference_framework="onnx")

    def score(self, frame: np.ndarray) -> float:
        return float(max(self.model.predict(frame).values()))

    def reset(self) -> None:
        self.model.reset()  # clear the internal buffer so one phrase cannot fire twice


class WakeWordRecorder:
    needs_keyboard = False  # run_voice uses this to skip the "press Enter" prompts

    def __init__(
        self,
        detector=None,
        sample_rate: int = SAMPLE_RATE,
        max_seconds: float = 15.0,
        threshold: float = 0.5,       # wake-word score needed to trigger
        silence_s: float = 1.0,       # stop after this much quiet
        speech_rms: float = 0.015,    # loudness that counts as "talking" (tune per mic)
        no_speech_s: float = 4.0,     # give up if nobody speaks after the wake word
        idle: threading.Event | None = None,  # SpeechQueue.idle: ignore the mic while the coach talks
        on_wake: Callable[[], None] | None = None,
        device: int | str | None = None,
    ) -> None:
        self.detector = detector
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.threshold = threshold
        self.silence_s = silence_s
        self.speech_rms = speech_rms
        self.no_speech_s = no_speech_s
        self.idle = idle
        self.on_wake = on_wake
        self.device = device

    # --------------------------------------------------------------- pure logic
    def capture(self, frames: Iterable[np.ndarray]) -> tuple[np.ndarray, float]:
        """Wait for the wake word, then collect audio until silence. Testable without a mic."""
        it = iter(frames)
        for f in it:
            if self.idle is not None and not self.idle.is_set():
                self.detector.reset()  # the coach is speaking: do not listen to ourselves
                continue
            if self.detector.score(f) >= self.threshold:
                break
        else:
            return np.zeros(0, dtype=np.float32), time.perf_counter()
        self.detector.reset()
        if self.on_wake:
            self.on_wake()

        frame_s = FRAME / self.sample_rate
        chunks: list[np.ndarray] = []
        spoke, quiet, elapsed = False, 0.0, 0.0
        for f in it:
            x = f.astype(np.float32) / 32768.0
            chunks.append(x)
            elapsed += frame_s
            if float(np.sqrt(np.mean(x * x))) >= self.speech_rms:
                spoke, quiet = True, 0.0
            else:
                quiet += frame_s
            if spoke and quiet >= self.silence_s:
                break
            if not spoke and elapsed >= self.no_speech_s:
                return np.zeros(0, dtype=np.float32), time.perf_counter()
            if elapsed >= self.max_seconds:
                break
        released = time.perf_counter() - (quiet if spoke else 0.0)  # when speech actually ended
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return audio, released

    # ------------------------------------------------------------ microphone
    def _mic_frames(self) -> Iterator[np.ndarray]:
        import sounddevice as sd

        q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)

        def cb(indata, frames, t, status):  # noqa: ARG001
            try:
                q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass  # drop audio rather than block the audio thread

        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="int16",
                            blocksize=FRAME, callback=cb, device=self.device):
            while True:
                yield q.get()

    def record(self, wait_start=None, wait_stop=None) -> tuple[np.ndarray, float]:
        """wait_start / wait_stop are ignored: the wake word and silence replace them."""
        if self.detector is None:
            self.detector = OpenWakeWordDetector()
        return self.capture(self._mic_frames())