"""Interval announcements (deterministic templates, no LLM in the loop).

Fires on each completed km split (or every `every_km`) and optionally every
`every_s` seconds. Templated text means zero model latency and no risk of a
hallucinated number in routine updates.
"""

from __future__ import annotations

from .telemetry import RunSnapshot, Split
from .units import fmt_duration, fmt_pace


class Announcer:
    def __init__(self, every_km: float = 1.0, every_s: float | None = None) -> None:
        self.every_km = every_km
        self.every_s = every_s
        self._next_km = every_km
        self._next_t = every_s

    def check(self, snap: RunSnapshot, new_splits: list[Split]) -> list[str]:
        out: list[str] = []
        km = snap.distance_km
        if self.every_km and km >= self._next_km:
            while km >= self._next_km:
                self._next_km += self.every_km
            out.append(self._distance_msg(snap, new_splits))
        if self.every_s and self._next_t is not None and snap.elapsed_s >= self._next_t:
            while snap.elapsed_s >= self._next_t:
                self._next_t += self.every_s
            if not out:  # don't double-announce on the same tick
                out.append(self._time_msg(snap))
        return out

    @staticmethod
    def _hr_bit(snap: RunSnapshot) -> str:
        if snap.heart_rate is None:
            return ""
        return f" Heart rate {snap.heart_rate} bpm, zone {snap.hr_zone}."

    def _distance_msg(self, snap: RunSnapshot, new_splits: list[Split]) -> str:
        if new_splits and self.every_km == 1.0:
            sp = new_splits[-1]
            return (
                f"Kilometre {sp.index} in {fmt_pace(sp.time_s)}. "
                f"Total time {fmt_duration(snap.elapsed_s)}, average pace {fmt_pace(snap.avg_pace_s_per_km)} /km."
                + self._hr_bit(snap)
            )
        return (
            f"{snap.distance_km:.1f} km in {fmt_duration(snap.elapsed_s)}. "
            f"Current pace {fmt_pace(snap.current_pace_s_per_km)} /km." + self._hr_bit(snap)
        )

    def _time_msg(self, snap: RunSnapshot) -> str:
        return (
            f"{fmt_duration(snap.elapsed_s)} elapsed. {snap.distance_km:.2f} km, "
            f"current pace {fmt_pace(snap.current_pace_s_per_km)} /km." + self._hr_bit(snap)
        )
