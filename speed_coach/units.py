"""Formatting helpers for paces, durations and distances.

Text answers use compact written forms ("5:42 /km", "31:10", "3.2 km") so they are
easy to check in evaluation. `to_speech` turns those into natural spoken English
just before text-to-speech.
"""

from __future__ import annotations

import re


def fmt_pace(sec_per_km: float | None) -> str:
    """342 -> '5:42'. Returns '--:--' when pace is unknown (e.g. standing still)."""
    if sec_per_km is None or sec_per_km <= 0:
        return "--:--"
    total = int(round(sec_per_km))
    return f"{total // 60}:{total % 60:02d}"


def fmt_duration(seconds: float | None) -> str:
    """1870 -> '31:10', 3723 -> '1:02:03'."""
    if seconds is None:
        return "--:--"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fmt_km(meters: float, decimals: int = 2) -> str:
    return f"{meters / 1000:.{decimals}f}"


def parse_clock(text: str) -> int:
    """'5:42' -> 342, '1:02:03' -> 3723."""
    parts = [int(p) for p in text.split(":")]
    total = 0
    for p in parts:
        total = total * 60 + p
    return total


_PACE_RE = re.compile(r"(\d{1,2}):(\d{2})\s*(?:/\s*km|per\s*(?:km|kilomet(?:re|er)s?))", re.I)
_HMS_RE = re.compile(r"\b(\d{1,2}):(\d{2}):(\d{2})\b")
_MS_RE = re.compile(r"\b(\d{1,3}):(\d{2})\b")


def _spoken_minsec(m: int, s: int) -> str:
    mins = f"{m} minute" + ("" if m == 1 else "s")
    if s == 0:
        return mins
    return f"{mins} {s}"


def to_speech(text: str) -> str:
    """Rewrite compact written units into something a TTS engine reads naturally.

    '5:42 /km'  -> '5 minutes 42 per kilometre'
    '1:02:03'   -> '1 hour 2 minutes 3 seconds'
    '31:10'     -> '31 minutes 10 seconds'
    '148 bpm'   -> '148 beats per minute'
    '3.2 km'    -> '3.2 kilometres'
    """
    out = _PACE_RE.sub(lambda m: f"{_spoken_minsec(int(m[1]), int(m[2]))} per kilometre", text)
    out = _HMS_RE.sub(
        lambda m: f"{int(m[1])} hour{'s' if int(m[1]) != 1 else ''} {int(m[2])} minutes {int(m[3])} seconds",
        out,
    )
    out = _MS_RE.sub(
        lambda m: f"{int(m[1])} minutes {int(m[2])} seconds" if int(m[2]) else f"{int(m[1])} minutes",
        out,
    )
    out = re.sub(r"(\d+)\s*-\s*(\d+)", r"\1 to \2", out)  # ranges: 117-136 -> 117 to 136
    out = re.sub(r"\bbpm\b", "beats per minute", out, flags=re.I)
    out = re.sub(r"(\d)\s*km\b", r"\1 kilometres", out)
    out = re.sub(r"\bkm\b", "kilometre", out)
    out = re.sub(r"\s+/\s*", " per ", out)
    return out
