import numpy as np
from speed_coach.voice.wake import WakeWordRecorder, FRAME


class FakeDetector:
    def __init__(self, hot_frame): self.n, self.hot, self.resets = 0, hot_frame, 0
    def score(self, f):
        self.n += 1
        return 0.9 if self.n == self.hot else 0.0
    def reset(self): self.resets += 1


def frames(kind_list):
    amp = {"q": 0, "t": 8000}  # quiet / talking, int16
    for k in kind_list:
        yield (np.full(FRAME, amp[k], dtype=np.int16) if k == "t"
               else np.zeros(FRAME, dtype=np.int16))


def test_wake_then_speech_then_silence():
    rec = WakeWordRecorder(detector=FakeDetector(hot_frame=3))
    audio, _ = rec.capture(frames("qqq" + "tttt" + "q" * 20))  # wake on frame 3
    assert 4 * FRAME <= audio.size <= 4 * FRAME + 13 * FRAME  # speech + ~1 s quiet, then stop


def test_no_wake_word_returns_empty():
    audio, _ = WakeWordRecorder(detector=FakeDetector(hot_frame=99)).capture(frames("q" * 10))
    assert audio.size == 0


def test_wake_but_nobody_speaks_gives_up():
    audio, _ = WakeWordRecorder(detector=FakeDetector(1), no_speech_s=1.0).capture(frames("q" * 60))
    assert audio.size == 0


def test_ignores_wake_word_while_coach_is_speaking():
    import threading
    busy = threading.Event()  # not set = coach is speaking
    det = FakeDetector(hot_frame=1)
    audio, _ = WakeWordRecorder(detector=det, idle=busy).capture(frames("tttt"))
    assert audio.size == 0 and det.n == 0  # detector never even scored