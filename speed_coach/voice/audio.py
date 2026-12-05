"""Push-to-talk microphone capture.

Press Enter to start talking, Enter again to stop. Many Bluetooth headphones send
a media key on button press; map it to Enter (or use --ptt-key with pynput) to
get true hands-free push-to-talk from the headphone button.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

SAMPLE_RATE = 16_000  # what Whisper models expect


class PushToTalkRecorder:
    def __init__(self, sample_rate: int = SAMPLE_RATE, max_seconds: float = 15.0, device: int | str | None = None):
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.device = device

    def record(self, wait_start: Callable[[], None] = input, wait_stop: Callable[[], None] = input) -> tuple[np.ndarray, float]:
        """Blocks: wait_start() -> record -> wait_stop(). Returns (mono float32 audio, t_released)."""
        import sounddevice as sd  # optional dependency

        wait_start()
        chunks: list[np.ndarray] = []
        stop = threading.Event()

        def cb(indata, frames, t, status):  # noqa: ARG001
            chunks.append(indata[:, 0].copy())

        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", callback=cb, device=self.device):
            stopper = threading.Thread(target=lambda: (wait_stop(), stop.set()), daemon=True)
            stopper.start()
            stop.wait(timeout=self.max_seconds)
        released = time.perf_counter()
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return audio, released


def play_pcm(audio: np.ndarray, sample_rate: int) -> None:
    import sounddevice as sd

    sd.play(audio, sample_rate)
    sd.wait()
