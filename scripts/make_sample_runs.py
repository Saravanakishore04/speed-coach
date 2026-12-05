"""Generate data/sample_runs.json: a synthetic, clearly-labelled training history.

Eight weeks of runs at the lake loop with a gentle fitness trend (easy pace
getting faster at a slightly lower heart rate), so progress questions have
something real to compare against. Deterministic (seeded).
"""

from __future__ import annotations

import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speed_coach.history import RunSummary, save_runs_json  # noqa: E402

NOTES = ["felt good", "windy on the far side of the lake", "legs heavy after a long shift",
         "humid", "cold start, warmed up after 2 km", "relaxed, chatted with a friend", "rain", ""]


def make(seed: int = 42) -> list[RunSummary]:
    rng = random.Random(seed)
    start = date(2026, 10, 1)
    plan = ["easy", "tempo", "easy", "long"] * 4  # 16 runs, ~every 3.5 days
    runs: list[RunSummary] = []
    for i, kind in enumerate(plan):
        day = start + timedelta(days=round(i * 3.5))
        progress = i / (len(plan) - 1)  # 0 -> 1 over the block
        if kind == "easy":
            dist = rng.choice([5.0, 5.2, 6.0])
            pace = 410 - 22 * progress + rng.gauss(0, 4)
            hr = 141 - 6 * progress + rng.gauss(0, 1.5)
            zones = {"z1": 4.0, "z2": round(82 - 4 * (1 - progress), 1), "z3": round(14 + 4 * (1 - progress), 1)}
        elif kind == "tempo":
            dist = rng.choice([6.0, 7.0])
            pace = 345 - 18 * progress + rng.gauss(0, 4)
            hr = 160 - 3 * progress + rng.gauss(0, 1.5)
            zones = {"z2": 35.0, "z3": 15.0, "z4": 47.0, "z5": 3.0}
        else:  # long
            dist = 8.0 + 2 * progress + rng.choice([0, 0.5])
            pace = 420 - 15 * progress + rng.gauss(0, 4)
            hr = 143 - 4 * progress + rng.gauss(0, 1.5)
            zones = {"z1": 3.0, "z2": 75.0, "z3": 22.0}
        n_full = int(dist)
        splits = []
        for k in range(n_full):
            shape = 6 if k == 0 else (-4 if k == n_full - 1 else 0)  # slow first km, quicker last
            if kind == "tempo" and 1 <= k < n_full - 1:
                shape -= 25
            splits.append(round(pace + shape + rng.gauss(0, 3), 1))
        partial = dist - n_full
        duration = sum(splits) + partial * pace
        runs.append(RunSummary(
            run_id=f"sample-{day.isoformat()}",
            date=day.isoformat(),
            run_type=kind,
            distance_km=round(dist, 2),
            duration_s=round(duration, 1),
            avg_hr=round(hr, 1),
            max_hr=round(hr + rng.uniform(10, 18)),
            split_paces=splits,
            zone_pct=zones,
            location="lake loop",
            notes=rng.choice(NOTES),
        ))
    return runs


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "sample_runs.json"
    runs = make()
    save_runs_json(runs, out)
    print(f"wrote {len(runs)} runs to {out}")
