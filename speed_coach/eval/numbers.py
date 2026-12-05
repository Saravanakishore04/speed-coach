"""Numeric mention extraction + grounding.

A number in an answer is *grounded* if it equals some value in the tool outputs
(or the user's question) up to the rounding implied by how it was written:
"2.5 km" is grounded by 2.54, "6:05" by 365 s (+/-1 s), "20" by 20 or -20.
Anything else is counted as a hallucinated number.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_CLOCK_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])")
_NUM_RE = re.compile(r"(?<![\w.:])(\d+(?:\.\d+)?)(?![\d:])")  # signs ignored; candidates include |x|


@dataclass(frozen=True)
class Mention:
    value: float | str
    kind: str          # "clock" (seconds) | "number" | "date"
    raw: str
    decimals: int = 0  # for rounding tolerance

    def tolerance(self) -> float:
        if self.kind == "clock":
            return 1.0
        return 0.5 * 10 ** (-self.decimals) + 1e-9


def extract(text: str) -> list[Mention]:
    out: list[Mention] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    for m in _DATE_RE.finditer(text):
        out.append(Mention(m.group(1), "date", m.group(0)))
        taken.append(m.span())
    for m in _CLOCK_RE.finditer(text):
        if not free(*m.span()):
            continue
        a, b, c = m.groups()
        secs = int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)
        out.append(Mention(float(secs), "clock", m.group(0)))
        taken.append(m.span())
    for m in _NUM_RE.finditer(text):
        if not free(*m.span()):
            continue
        raw = m.group(1)
        dec = len(raw.split(".")[1]) if "." in raw else 0
        out.append(Mention(float(raw), "number", raw, dec))
        taken.append(m.span())
    return out


def _flatten(obj: Any) -> Iterable[Any]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(k)
            yield from _flatten(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _flatten(v)
    else:
        yield obj


@dataclass
class Candidates:
    numbers: set[float] = field(default_factory=set)
    clocks: set[float] = field(default_factory=set)
    dates: set[str] = field(default_factory=set)

    def add_text(self, text: str) -> None:
        for m in extract(text):
            if m.kind == "date":
                self.dates.add(str(m.value))
            elif m.kind == "clock":
                self.clocks.add(float(m.value))
            else:
                self.numbers.add(float(m.value))
                self.numbers.add(abs(float(m.value)))

    def add_value(self, v: Any) -> None:
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            self.numbers.add(float(v))
            self.numbers.add(abs(float(v)))
            self.clocks.add(abs(float(v)))  # *_s fields can be spoken as m:ss
        elif isinstance(v, str):
            self.add_text(v)


def candidates_from(tool_outputs: Iterable[str], extra_text: Iterable[str] = ()) -> Candidates:
    c = Candidates()
    for out in tool_outputs:
        try:
            data = json.loads(out)
            for v in _flatten(data):
                c.add_value(v)
        except (json.JSONDecodeError, TypeError):
            c.add_text(str(out))
    for t in extra_text:
        c.add_text(t)
    return c


def is_grounded(m: Mention, c: Candidates) -> bool:
    if m.kind == "date":
        return m.value in c.dates
    tol = m.tolerance()
    v = float(m.value)
    # clocks can be grounded by numeric *_s fields and vice versa ("115 seconds" <- now_vs_then_s)
    return any(abs(v - x) <= tol for x in c.clocks | c.numbers)


@dataclass
class GroundingResult:
    total: int
    grounded: int
    ungrounded: list[str]

    @property
    def score(self) -> float:
        return 1.0 if self.total == 0 else self.grounded / self.total


def check_grounding(answer: str, tool_outputs: Iterable[str], question: str = "") -> GroundingResult:
    c = candidates_from(tool_outputs, [question])
    mentions = extract(answer)
    bad = [m.raw for m in mentions if not is_grounded(m, c)]
    return GroundingResult(total=len(mentions), grounded=len(mentions) - len(bad), ungrounded=bad)
