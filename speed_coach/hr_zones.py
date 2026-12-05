"""Heart-rate zone model (5 zones).

Two methods are supported:
  * percent_max  - zones as % of max HR (50/60/70/80/90/100)
  * karvonen     - zones as % of heart-rate reserve (needs resting HR)
"""

from __future__ import annotations

from dataclasses import dataclass, field

ZONE_FRACTIONS = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
ZONE_NAMES = {
    0: "below zone 1",
    1: "zone 1 (recovery)",
    2: "zone 2 (easy / aerobic)",
    3: "zone 3 (tempo)",
    4: "zone 4 (threshold)",
    5: "zone 5 (max effort)",
}


@dataclass(frozen=True)
class HRZones:
    max_hr: int = 195
    resting_hr: int | None = 60
    method: str = "percent_max"  # or "karvonen"
    fractions: tuple[float, ...] = field(default=ZONE_FRACTIONS)

    @classmethod
    def from_age(cls, age: int, resting_hr: int | None = None, method: str = "percent_max") -> "HRZones":
        return cls(max_hr=220 - age, resting_hr=resting_hr, method=method)

    def _bpm(self, frac: float) -> float:
        if self.method == "karvonen" and self.resting_hr is not None:
            return self.resting_hr + frac * (self.max_hr - self.resting_hr)
        return frac * self.max_hr

    def range_for(self, zone: int) -> tuple[int, int]:
        """Inclusive-ish bpm range for a zone 1..5."""
        if not 1 <= zone <= 5:
            raise ValueError("zone must be 1..5")
        lo = self._bpm(self.fractions[zone - 1])
        hi = self._bpm(self.fractions[zone])
        return int(round(lo)), int(round(hi))

    def zone_for(self, hr: float | None) -> int | None:
        if hr is None:
            return None
        for z in range(5, 0, -1):
            if hr >= self._bpm(self.fractions[z - 1]):
                return z
        return 0

    def table(self) -> dict[int, tuple[int, int]]:
        return {z: self.range_for(z) for z in range(1, 6)}

    def pct_max(self, hr: float) -> float:
        return 100.0 * hr / self.max_hr
