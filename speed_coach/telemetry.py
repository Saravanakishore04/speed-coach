"""Live run telemetry.

`RunSession` ingests raw samples (elapsed seconds, cumulative distance, heart rate)
from any source - the simulator today, a phone GPS / BLE heart-rate strap later -
and maintains derived state: rolling pace, average pace, km splits and time in
heart-rate zones. Everything the agent says about the current run comes from a
`RunSnapshot` produced here.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .hr_zones import ZONE_NAMES, HRZones
from .units import fmt_duration, fmt_pace


@dataclass(frozen=True)
class Sample:
    t: float               # elapsed seconds since start
    distance_m: float      # cumulative distance in metres
    hr: int | None = None  # heart rate in bpm (None = no reading)


@dataclass(frozen=True)
class Split:
    index: int              # 1-based km number
    distance_m: float       # split length (1000 except possibly last partial)
    time_s: float           # split duration
    end_elapsed_s: float    # elapsed time when split finished
    avg_hr: float | None

    @property
    def pace_s_per_km(self) -> float:
        return self.time_s / (self.distance_m / 1000.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "km": self.index,
            "time_s": round(self.time_s, 1),
            "pace": f"{fmt_pace(self.pace_s_per_km)} /km",
            "pace_s_per_km": round(self.pace_s_per_km, 1),
            "avg_hr": round(self.avg_hr) if self.avg_hr is not None else None,
        }


@dataclass
class RunGoal:
    run_type: str = "easy"                 # easy | tempo | long | intervals | race
    target_zone: int | None = 2            # HR zone to stay in (None = no zone goal)
    target_distance_km: float | None = None
    target_time_s: float | None = None     # goal finish time for target distance

    def describe(self) -> str:
        bits = [f"{self.run_type} run"]
        if self.target_zone:
            bits.append(f"stay in zone {self.target_zone}")
        if self.target_distance_km:
            bits.append(f"{self.target_distance_km:g} km")
        if self.target_time_s:
            bits.append(f"in {fmt_duration(self.target_time_s)}")
        return ", ".join(bits)


@dataclass(frozen=True)
class RunSnapshot:
    elapsed_s: float
    distance_m: float
    current_pace_s_per_km: float | None
    avg_pace_s_per_km: float | None
    heart_rate: int | None
    hr_zone: int | None
    splits: tuple[Split, ...]
    zone_time_s: dict[int, float]
    goal: RunGoal
    zones: HRZones
    started_at: datetime

    @property
    def distance_km(self) -> float:
        return self.distance_m / 1000.0

    def to_dict(self) -> dict[str, Any]:
        """Tool-friendly view: raw numbers plus pre-formatted strings."""
        last = self.splits[-1] if self.splits else None
        return {
            "elapsed": fmt_duration(self.elapsed_s),
            "elapsed_s": round(self.elapsed_s),
            "distance_km": round(self.distance_km, 2),
            "current_pace": f"{fmt_pace(self.current_pace_s_per_km)} /km",
            "current_pace_s_per_km": round(self.current_pace_s_per_km) if self.current_pace_s_per_km else None,
            "avg_pace": f"{fmt_pace(self.avg_pace_s_per_km)} /km",
            "avg_pace_s_per_km": round(self.avg_pace_s_per_km) if self.avg_pace_s_per_km else None,
            "heart_rate_bpm": self.heart_rate,
            "hr_zone": self.hr_zone,
            "hr_zone_name": ZONE_NAMES.get(self.hr_zone) if self.hr_zone is not None else None,
            "km_completed": len(self.splits),
            "last_split": last.to_dict() if last else None,
            "goal": self.goal.describe(),
        }


class RunSession:
    """Thread-safe accumulator of live telemetry."""

    def __init__(
        self,
        zones: HRZones | None = None,
        goal: RunGoal | None = None,
        pace_window_s: float = 30.0,
        started_at: datetime | None = None,
    ) -> None:
        self.zones = zones or HRZones()
        self.goal = goal or RunGoal()
        self.pace_window_s = pace_window_s
        self.started_at = started_at or datetime.now()
        self._lock = threading.RLock()
        self._samples: list[Sample] = []
        self._window: deque[Sample] = deque()
        self._splits: list[Split] = []
        self._zone_time: dict[int, float] = {z: 0.0 for z in range(0, 6)}
        self._split_hr: list[int] = []
        self._split_start_t = 0.0
        self.finished = False

    # ------------------------------------------------------------------ ingest
    def add_sample(self, s: Sample) -> list[Split]:
        """Add a sample; returns any km splits completed by it."""
        with self._lock:
            new_splits: list[Split] = []
            prev = self._samples[-1] if self._samples else None
            if prev is not None and s.t <= prev.t:
                return new_splits  # ignore out-of-order / duplicate samples
            self._samples.append(s)

            if prev is not None:
                dt = s.t - prev.t
                z = self.zones.zone_for(prev.hr)
                if z is not None:
                    self._zone_time[z] += dt
                # km boundary crossings (interpolated)
                next_km = len(self._splits) + 1
                while s.distance_m >= next_km * 1000.0 and s.distance_m > prev.distance_m:
                    frac = (next_km * 1000.0 - prev.distance_m) / (s.distance_m - prev.distance_m)
                    cross_t = prev.t + frac * dt
                    if s.hr is not None:
                        self._split_hr.append(s.hr)
                    hrs = self._split_hr
                    split = Split(
                        index=next_km,
                        distance_m=1000.0,
                        time_s=cross_t - self._split_start_t,
                        end_elapsed_s=cross_t,
                        avg_hr=(sum(hrs) / len(hrs)) if hrs else None,
                    )
                    self._splits.append(split)
                    new_splits.append(split)
                    self._split_start_t = cross_t
                    self._split_hr = []
                    next_km += 1
            if s.hr is not None:
                self._split_hr.append(s.hr)

            self._window.append(s)
            while self._window and s.t - self._window[0].t > self.pace_window_s:
                self._window.popleft()
            return new_splits

    # ------------------------------------------------------------------ derived
    def _current_pace(self) -> float | None:
        if len(self._window) < 2:
            return None
        a, b = self._window[0], self._window[-1]
        dd, dt = b.distance_m - a.distance_m, b.t - a.t
        if dt < 5 or dd < 10:  # basically stationary
            return None
        return dt / (dd / 1000.0)

    def _current_hr(self) -> int | None:
        # last reading within 10 s counts as "current"
        for s in reversed(self._samples[-10:]):
            if s.hr is not None:
                return s.hr
        return None

    def snapshot(self) -> RunSnapshot:
        with self._lock:
            last = self._samples[-1] if self._samples else Sample(0.0, 0.0, None)
            avg = last.t / (last.distance_m / 1000.0) if last.distance_m > 50 else None
            hr = self._current_hr()
            return RunSnapshot(
                elapsed_s=last.t,
                distance_m=last.distance_m,
                current_pace_s_per_km=self._current_pace(),
                avg_pace_s_per_km=avg,
                heart_rate=hr,
                hr_zone=self.zones.zone_for(hr),
                splits=tuple(self._splits),
                zone_time_s=dict(self._zone_time),
                goal=self.goal,
                zones=self.zones,
                started_at=self.started_at,
            )

    def samples(self) -> list[Sample]:
        with self._lock:
            return list(self._samples)

    def hr_samples_since(self, seconds: float) -> list[tuple[float, int | None]]:
        with self._lock:
            if not self._samples:
                return []
            cutoff = self._samples[-1].t - seconds
            return [(s.t, s.hr) for s in self._samples if s.t >= cutoff]

    def hr_stats(self) -> dict[str, float | None]:
        with self._lock:
            hrs = [s.hr for s in self._samples if s.hr is not None]
        if not hrs:
            return {"avg_hr": None, "max_hr": None}
        return {"avg_hr": sum(hrs) / len(hrs), "max_hr": max(hrs)}


def snapshot_as_json_dict(snap: RunSnapshot) -> dict[str, Any]:
    d = snap.to_dict()
    d["splits"] = [sp.to_dict() for sp in snap.splits]
    return d


__all__ = [
    "Sample",
    "Split",
    "RunGoal",
    "RunSnapshot",
    "RunSession",
    "snapshot_as_json_dict",
]
