"""Telemetry sources.

GPS tracking is out of scope for now, so runs are driven by a deterministic
simulator (pace profile + physiological heart-rate model). `CsvReplaySource`
replays recorded data, which is the seam where a real phone GPS / BLE strap feed
plugs in later.
"""

from __future__ import annotations

import csv
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

from .hr_zones import HRZones
from .telemetry import Sample


class TelemetrySource(Protocol):
    def samples(self) -> Iterator[Sample]: ...


@dataclass
class Segment:
    duration_s: float
    pace_s_per_km: float
    label: str = ""
    hr_override: int | None = None   # force HR (e.g. to simulate a spike)
    hr_dropout: bool = False         # no HR readings in this segment


# Paces assume a runner whose threshold pace is ~5:00 /km.
PROFILES: dict[str, list[Segment]] = {
    "easy": [Segment(60 * 40, 390, "easy")],
    "tempo": [
        Segment(60 * 10, 380, "warm-up"),
        Segment(60 * 20, 305, "tempo"),
        Segment(60 * 10, 390, "cool-down"),
    ],
    "intervals": [Segment(60 * 8, 380, "warm-up")]
    + [s for _ in range(5) for s in (Segment(180, 285, "rep"), Segment(120, 420, "jog"))]
    + [Segment(60 * 8, 400, "cool-down")],
    "fade": [Segment(60 * 12, 340, "strong start"), Segment(60 * 12, 375, "settling"), Segment(60 * 12, 420, "fading")],
    "hr_spike": [
        Segment(60 * 6, 370, "easy"),
        Segment(25, 370, "spike", hr_override=190),
        Segment(60 * 6, 370, "easy"),
    ],
    "zone_drift": [Segment(60 * 8, 380, "easy"), Segment(60 * 10, 330, "too fast for zone 2")],
    "dropout": [Segment(60 * 5, 375, "easy"), Segment(40, 375, "strap lost", hr_dropout=True), Segment(60 * 5, 375, "easy")],
}


@dataclass
class SimulatedRun:
    """Deterministic run simulator (seeded)."""

    profile: list[Segment] | str = "easy"
    zones: HRZones = field(default_factory=HRZones)
    threshold_pace_s_per_km: float = 300.0
    seed: int = 7
    dt: float = 1.0
    hr_lag_tau_s: float = 25.0
    drift_bpm_per_min: float = 0.2

    def __post_init__(self) -> None:
        if isinstance(self.profile, str):
            if self.profile not in PROFILES:
                raise ValueError(f"unknown profile {self.profile!r}; choose from {sorted(PROFILES)}")
            self.profile = PROFILES[self.profile]

    @property
    def total_duration_s(self) -> float:
        return sum(s.duration_s for s in self.profile)  # type: ignore[union-attr]

    def _target_hr(self, speed_ratio: float, elapsed_min: float) -> float:
        rest = self.zones.resting_hr or 60
        frac_hrr = 0.50 + (speed_ratio - 0.78) * 1.4
        frac_hrr = max(0.15, min(1.0, frac_hrr))
        return rest + frac_hrr * (self.zones.max_hr - rest) + self.drift_bpm_per_min * elapsed_min

    def samples(self, until_s: float | None = None) -> Iterator[Sample]:
        rng = random.Random(self.seed)
        t, dist = 0.0, 0.0
        hr = float(self.zones.resting_hr or 60) + 25  # walked to the start line
        yield Sample(0.0, 0.0, int(round(hr)))
        for seg in self.profile:  # type: ignore[union-attr]
            seg_t = 0.0
            while seg_t < seg.duration_s:
                t += self.dt
                seg_t += self.dt
                # pace wobble: slow sinusoid + noise (+/- ~3%)
                wobble = 1.0 + 0.02 * math.sin(t / 47.0) + rng.gauss(0, 0.01)
                pace = seg.pace_s_per_km * wobble
                dist += self.dt * 1000.0 / pace
                target = self._target_hr(self.threshold_pace_s_per_km / pace, t / 60.0)
                if seg.hr_override is not None:
                    target = seg.hr_override
                    hr += (target - hr) * 0.5  # spikes are fast
                else:
                    hr += (target - hr) * (self.dt / self.hr_lag_tau_s)
                reading = None if seg.hr_dropout else int(round(min(self.zones.max_hr + 5, hr + rng.gauss(0, 1.2))))
                yield Sample(round(t, 3), round(dist, 2), reading)
                if until_s is not None and t >= until_s:
                    return


class LiveFeed:
    """Wraps a source and paces it in (accelerated) real time."""

    def __init__(self, source: TelemetrySource, speed: float = 1.0) -> None:
        self.source = source
        self.speed = max(0.01, speed)

    def samples(self) -> Iterator[Sample]:
        start = time.monotonic()
        for s in self.source.samples():
            target = start + s.t / self.speed
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            yield s


class CsvReplaySource:
    """Replay a CSV with columns: t, distance_m, hr (hr may be blank)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def samples(self) -> Iterator[Sample]:
        with self.path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                hr = row.get("hr") or ""
                yield Sample(float(row["t"]), float(row["distance_m"]), int(float(hr)) if hr.strip() else None)
