"""Rule-based heart-rate safety alerts.

These run on every telemetry sample, independently of the LLM, so a slow or
failed model call can never delay a safety warning. Alerts are spoken with top
priority (they pre-empt routine announcements).

Not a medical device: thresholds are conservative coaching heuristics.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from .hr_zones import HRZones
from .telemetry import RunGoal, Sample

Level = Literal["critical", "warning", "info"]


@dataclass(frozen=True)
class Alert:
    rule: str
    level: Level
    message: str
    t: float

    def to_dict(self) -> dict:
        return {"rule": self.rule, "level": self.level, "message": self.message, "at_elapsed_s": round(self.t)}


@dataclass
class SafetyConfig:
    critical_pct_max: float = 0.95      # HR >= 95% of max ...
    critical_hold_s: float = 15.0       # ... for 15 s -> critical
    zone5_hold_s: float = 60.0          # zone 5 for 60 s on a non-interval run -> warning
    over_target_margin_bpm: int = 3     # above target-zone ceiling by this much ...
    over_target_hold_s: float = 45.0    # ... for 45 s -> coaching nudge
    spike_bpm: int = 30                 # rise of 30 bpm ...
    spike_window_s: float = 10.0        # ... within 10 s -> possible glitch / check in
    dropout_s: float = 20.0             # no HR reading for 20 s -> info
    cooldowns_s: dict[str, float] = field(
        default_factory=lambda: {
            "critical_hr": 30.0,
            "zone5_sustained": 120.0,
            "above_target_zone": 180.0,
            "hr_spike": 90.0,
            "hr_dropout": 180.0,
        }
    )


class SafetyMonitor:
    def __init__(self, zones: HRZones, goal: RunGoal, config: SafetyConfig | None = None) -> None:
        self.zones = zones
        self.goal = goal
        self.cfg = config or SafetyConfig()
        self._recent: deque[Sample] = deque()
        self._last_fired: dict[str, float] = {}
        self._since: dict[str, float | None] = {"critical": None, "z5": None, "over": None}
        self._last_hr_t: float | None = None
        self._had_hr = False
        self.history: list[Alert] = []

    def _fire(self, rule: str, level: Level, msg: str, t: float) -> Alert | None:
        last = self._last_fired.get(rule)
        if last is not None and t - last < self.cfg.cooldowns_s.get(rule, 60.0):
            return None
        self._last_fired[rule] = t
        alert = Alert(rule, level, msg, t)
        self.history.append(alert)
        return alert

    def _held(self, key: str, active: bool, t: float, hold: float) -> bool:
        if not active:
            self._since[key] = None
            return False
        since = self._since[key]
        if since is None:
            self._since[key] = since = t
        return t - since >= hold

    def check(self, s: Sample) -> list[Alert]:
        cfg = self.cfg
        out: list[Alert] = []
        t = s.t
        self._recent.append(s)
        while self._recent and t - self._recent[0].t > max(cfg.spike_window_s, 5):
            self._recent.popleft()

        # --- dropout -------------------------------------------------------
        if s.hr is None:
            if self._had_hr and self._last_hr_t is not None and t - self._last_hr_t >= cfg.dropout_s:
                a = self._fire("hr_dropout", "info", "Heart rate signal lost. Check your strap.", t)
                if a:
                    out.append(a)
            # rules below need a reading
            self._since = {k: None for k in self._since}
            return out
        self._had_hr = True
        self._last_hr_t = t
        hr = s.hr

        # --- critical: very high HR held ----------------------------------
        crit_bpm = cfg.critical_pct_max * self.zones.max_hr
        if self._held("critical", hr >= crit_bpm, t, cfg.critical_hold_s):
            a = self._fire(
                "critical_hr",
                "critical",
                f"Heart rate {hr} bpm, above {int(cfg.critical_pct_max * 100)} percent of your max. "
                "Slow down to a walk now.",
                t,
            )
            if a:
                out.append(a)

        # --- sudden spike --------------------------------------------------
        prior = [x.hr for x in self._recent if x.hr is not None and t - x.t <= cfg.spike_window_s]
        if prior and hr - min(prior) >= cfg.spike_bpm:
            a = self._fire(
                "hr_spike",
                "warning",
                f"Heart rate jumped from {min(prior)} to {hr} bpm in a few seconds. "
                "It may be a sensor glitch, but if you feel unwell, stop.",
                t,
            )
            if a:
                out.append(a)

        zone = self.zones.zone_for(hr) or 0
        # --- sustained zone 5 on a non-interval run ------------------------
        if self.goal.run_type not in ("intervals", "race"):
            if self._held("z5", zone >= 5, t, cfg.zone5_hold_s):
                a = self._fire(
                    "zone5_sustained", "warning", f"You've been in zone 5 for over a minute at {hr} bpm. Ease off.", t
                )
                if a:
                    out.append(a)

        # --- above target zone (coaching nudge) ----------------------------
        if self.goal.target_zone:
            ceiling = self.zones.range_for(self.goal.target_zone)[1]
            if self._held("over", hr > ceiling + cfg.over_target_margin_bpm, t, cfg.over_target_hold_s):
                a = self._fire(
                    "above_target_zone",
                    "info",
                    f"Heart rate {hr} bpm is above zone {self.goal.target_zone}, which tops out at {ceiling}. "
                    "Ease off a little.",
                    t,
                )
                if a:
                    out.append(a)
        return out

    def recent_alerts(self, n: int = 5) -> list[Alert]:
        return self.history[-n:]
