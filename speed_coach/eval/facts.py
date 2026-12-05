"""Ground-truth facts for evaluation, computed *independently* from raw telemetry.

The harness doesn't trust the tools: expected values are recomputed here from the
session / history so a buggy tool and an LLM that faithfully repeats it would
still fail the accuracy check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..history import RunHistoryStore
from ..safety import SafetyMonitor
from ..telemetry import RunSession
from .numbers import Mention


@dataclass
class FactEnv:
    session: RunSession
    history: RunHistoryStore
    safety: SafetyMonitor
    today: str


@dataclass(frozen=True)
class Expected:
    name: str
    value: float
    kind: str        # "clock" (seconds) | "number"
    tol: float

    def matched_by(self, mentions: list[Mention]) -> bool:
        for m in mentions:
            if m.kind == "date":
                continue
            if self.kind == "clock" and m.kind != "clock":
                continue
            if self.kind == "number" and m.kind != "number":
                continue
            allowed = self.tol + (m.tolerance() if m.kind == "number" else 0.0)  # allow written rounding
            if abs(float(m.value) - self.value) <= allowed:
                return True
        return False


FactFn = Callable[[FactEnv, dict[str, Any]], tuple[float, str, float]]


def _snap(env: FactEnv):
    return env.session.snapshot()


def _last_same_type(env: FactEnv):
    s = _snap(env)
    runs = [r for r in env.history.all_runs(s.goal.run_type) if r.date <= env.today and r.time_at_km(s.distance_km)]
    return runs[-1] if runs else None


def _trend_runs(env: FactEnv, args: dict[str, Any]):
    runs = env.history.all_runs(args.get("run_type"))
    return runs[-int(args.get("last_n", 6)):]


FACTS: dict[str, FactFn] = {
    # name: (value, kind, default tolerance)
    "current_pace": lambda e, a: (_snap(e).current_pace_s_per_km, "clock", 2),
    "avg_pace": lambda e, a: (_snap(e).avg_pace_s_per_km, "clock", 2),
    "elapsed": lambda e, a: (_snap(e).elapsed_s, "clock", 2),
    "distance_km": lambda e, a: (_snap(e).distance_km, "number", 0.05),
    "heart_rate": lambda e, a: (_snap(e).heart_rate, "number", 1),
    "hr_zone": lambda e, a: (_snap(e).hr_zone, "number", 0),
    "target_zone_ceiling": lambda e, a: (_snap(e).zones.range_for(_snap(e).goal.target_zone)[1], "number", 1),
    "last_split_pace": lambda e, a: (_snap(e).splits[-1].pace_s_per_km, "clock", 2),
    "required_pace": lambda e, a: (
        (a["target_time_min"] * 60 - _snap(e).elapsed_s) / (a["target_distance_km"] - _snap(e).distance_km),
        "clock",
        2,
    ),
    "vs_last_same_type_s": lambda e, a: (
        abs(_snap(e).elapsed_s - _last_same_type(e).time_at_km(_snap(e).distance_km)),  # type: ignore[union-attr]
        "number",
        2,
    ),
    "trend_first_pace": lambda e, a: (_trend_runs(e, a)[0].avg_pace_s_per_km, "clock", 2),
    "trend_latest_pace": lambda e, a: (_trend_runs(e, a)[-1].avg_pace_s_per_km, "clock", 2),
    "fastest_run_pace": lambda e, a: (
        min(r.avg_pace_s_per_km for r in e.history.all_runs()), "clock", 2
    ),
    "alert_count": lambda e, a: (len(e.safety.history), "number", 0),
}


def expected_fact(env: FactEnv, spec: dict[str, Any]) -> Expected:
    name = spec["fact"]
    value, kind, tol = FACTS[name](env, spec)
    if value is None:
        raise ValueError(f"fact {name} has no value in this scenario")
    return Expected(name, float(value), kind, float(spec.get("tol", tol)))
