"""Agent tools. Every number the coach speaks should come out of one of these.

Each tool returns a JSON string containing raw numbers *and* pre-formatted
strings ("5:42 /km"), which makes it easy for the LLM to quote values verbatim
and for the evaluation harness to check numeric grounding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

from langchain_core.tools import BaseTool, StructuredTool

from .history import RunHistoryStore, compare_to_history, progress_trend
from .safety import SafetyMonitor
from .telemetry import RunSession
from .units import fmt_duration, fmt_pace


@dataclass
class CoachContext:
    session: RunSession
    history: RunHistoryStore | None = None
    safety: SafetyMonitor | None = None
    today: str | None = None  # ISO date used to exclude "future" runs from history
    extra: dict[str, Any] = field(default_factory=dict)

    def today_iso(self) -> str:
        return self.today or self.session.started_at.date().isoformat() or date.today().isoformat()


def _j(d: Any) -> str:
    return json.dumps(d, ensure_ascii=False)


# ----------------------------------------------------------------- tool bodies
def _first(summary: str, d: dict[str, Any]) -> dict[str, Any]:
    """Put a ready-to-speak sentence first: small models quote it instead of picking the wrong field."""
    return {"summary": summary, **d}


def current_stats(ctx: CoachContext) -> dict[str, Any]:
    d = ctx.session.snapshot().to_dict()
    hr = f"; heart rate {d['heart_rate_bpm']} bpm (zone {d['hr_zone']})" if d["heart_rate_bpm"] else ""
    return _first(
        f"{d['distance_km']} km in {d['elapsed']}; current pace {d['current_pace']}, average {d['avg_pace']}{hr}.", d
    )


def splits(ctx: CoachContext, last_n: int = 3) -> dict[str, Any]:
    snap = ctx.session.snapshot()
    sp = [s.to_dict() for s in snap.splits]
    out: dict[str, Any] = {"km_completed": len(sp), "splits": sp[-max(1, last_n):] if sp else []}
    if len(sp) >= 2:
        fastest = min(snap.splits, key=lambda s: s.pace_s_per_km)
        slowest = max(snap.splits, key=lambda s: s.pace_s_per_km)
        out["fastest_km"] = fastest.to_dict()
        out["slowest_km"] = slowest.to_dict()
        diff = snap.splits[-1].pace_s_per_km - snap.splits[-2].pace_s_per_km
        out["last_vs_previous_s"] = round(diff)
        out["trend"] = "slowing" if diff > 3 else ("speeding up" if diff < -3 else "steady")
    if not sp:
        out["message"] = f"No full kilometre yet ({snap.distance_km:.2f} km so far)."
        return _first(out["message"], out)
    last = sp[-1]
    msg = f"Kilometre {last['km']} took {last['pace']}"
    if "trend" in out:
        msg += f"; {out['trend']} ({abs(out['last_vs_previous_s'])} s versus the kilometre before)"
    return _first(msg + ".", out)


def hr_zones(ctx: CoachContext) -> dict[str, Any]:
    snap = ctx.session.snapshot()
    zones = snap.zones
    total = sum(snap.zone_time_s.values()) or 1.0
    out: dict[str, Any] = {
        "heart_rate_bpm": snap.heart_rate,
        "hr_zone": snap.hr_zone,
        "pct_of_max": round(zones.pct_max(snap.heart_rate)) if snap.heart_rate else None,
        "max_hr": zones.max_hr,
        "zone_ranges_bpm": {f"zone {z}": f"{lo}-{hi}" for z, (lo, hi) in zones.table().items()},
        "time_in_zones": {
            f"zone {z}": {"time": fmt_duration(t), "pct": round(100 * t / total)}
            for z, t in snap.zone_time_s.items()
            if z > 0 and t > 0
        },
    }
    tz = snap.goal.target_zone
    if tz:
        lo, hi = zones.range_for(tz)
        out["target_zone"] = tz
        out["target_range_bpm"] = f"{lo}-{hi}"
        if snap.heart_rate is None:
            out["status"] = "no heart-rate reading"
        elif snap.heart_rate > hi:
            out["status"] = "above target zone"
            out["bpm_above_target"] = snap.heart_rate - hi
            out["advice"] = "slow down"
        elif snap.heart_rate < lo:
            out["status"] = "below target zone"
            out["bpm_below_target"] = lo - snap.heart_rate
            out["advice"] = "you can speed up a little"
        else:
            out["status"] = "in target zone"
            out["bpm_headroom_to_ceiling"] = hi - snap.heart_rate
            out["advice"] = "hold this effort"
        target_t = snap.zone_time_s.get(tz, 0.0)
        out["pct_time_in_target_zone"] = round(100 * target_t / total)
    hr = snap.heart_rate
    st = out.get("status")
    if hr is None:
        summary = "No heart-rate reading right now."
    elif st == "above target zone":
        summary = (f"Heart rate {hr} bpm is above target zone {tz} ({out['target_range_bpm']} bpm) "
                   f"by {out['bpm_above_target']} bpm: slow down.")
    elif st == "below target zone":
        summary = f"Heart rate {hr} bpm is below target zone {tz} ({out['target_range_bpm']} bpm): you can speed up a little."
    elif st == "in target zone":
        summary = f"Heart rate {hr} bpm is in target zone {tz} ({out['target_range_bpm']} bpm): hold this effort."
    else:
        summary = f"Heart rate {hr} bpm, zone {snap.hr_zone}."
    return _first(summary, out)


def pace_for_goal(
    ctx: CoachContext, target_distance_km: float | None = None, target_time_min: float | None = None
) -> dict[str, Any]:
    out = _pace_for_goal(ctx, target_distance_km, target_time_min)
    if "required_pace" in out and "remaining_km" in out:
        verdict = (" You're on track." if out.get("on_track")
                   else f" Speed up by {out.get('speed_up_by_s_per_km', 0)} s per km.")
        cur = f" Current pace {out['current_pace']}." if "current_pace" in out else ""
        summary = (f"Need {out['required_pace']} for the remaining {out['remaining_km']} km to finish "
                   f"{out['target_distance_km']:g} km in {out['target_time']}.{cur}{verdict}")
    elif "projected_finish" in out:
        summary = f"At the current pace you'd finish {out['target_distance_km']:g} km in {out['projected_finish']}."
    elif out.get("projections"):
        k, v = next(iter(out["projections"].items()))
        summary = f"No target set. At your average pace of {out['avg_pace']} you'd reach {k} in {v}."
    else:
        summary = out.get("message", "")
    return _first(summary, out)


def _pace_for_goal(
    ctx: CoachContext, target_distance_km: float | None = None, target_time_min: float | None = None
) -> dict[str, Any]:
    snap = ctx.session.snapshot()
    goal = snap.goal
    dist = target_distance_km or goal.target_distance_km
    t_goal = target_time_min * 60 if target_time_min else goal.target_time_s
    km_done = snap.distance_km
    out: dict[str, Any] = {
        "distance_km": round(km_done, 2),
        "elapsed": fmt_duration(snap.elapsed_s),
        "avg_pace": f"{fmt_pace(snap.avg_pace_s_per_km)} /km",
    }
    if not dist:
        # no goal: project the next round milestones at the current average pace
        if snap.avg_pace_s_per_km:
            out["projections"] = {
                f"{m} km": fmt_duration(m * snap.avg_pace_s_per_km) for m in (5, 10) if m > km_done
            }
        out["message"] = "No target set. Ask with a distance and time, e.g. '5k in 30 minutes'."
        return out
    remaining_km = dist - km_done
    out["target_distance_km"] = dist
    if remaining_km <= 0:
        out["message"] = f"Target distance of {dist:g} km already reached."
        return out
    out["remaining_km"] = round(remaining_km, 2)
    if snap.avg_pace_s_per_km:
        proj = snap.elapsed_s + remaining_km * (snap.current_pace_s_per_km or snap.avg_pace_s_per_km)
        out["projected_finish"] = fmt_duration(proj)
        out["projected_finish_s"] = round(proj)
    if t_goal:
        out["target_time"] = fmt_duration(t_goal)
        remaining_s = t_goal - snap.elapsed_s
        if remaining_s <= 0:
            out["on_track"] = False
            out["message"] = "The target time has already passed."
            return out
        req = remaining_s / remaining_km
        out["remaining_time"] = fmt_duration(remaining_s)
        out["required_pace"] = f"{fmt_pace(req)} /km"
        out["required_pace_s_per_km"] = round(req)
        cur = snap.current_pace_s_per_km or snap.avg_pace_s_per_km
        if cur:
            delta = cur - req  # positive -> need to speed up
            out["current_pace"] = f"{fmt_pace(cur)} /km"
            out["speed_up_by_s_per_km"] = round(delta) if delta > 0 else 0
            out["on_track"] = delta <= 0
    return out


def past_runs(ctx: CoachContext, query: str = "") -> dict[str, Any]:
    if ctx.history is None:
        return {"found": 0, "message": "Run history is not available."}
    out = compare_to_history(ctx.session.snapshot(), ctx.history, query, today=ctx.today_iso())
    if out.get("vs_most_recent") and out.get("found") == 1:
        summary = f"At {out['current_distance_km']} km you are {out['vs_most_recent']['summary']}."
    elif out.get("summary"):
        summary = out["summary"] + (f" That is {out['vs_most_recent']['summary']}." if out.get("vs_most_recent") else "")
    else:
        summary = out.get("message", "No comparable past run found.")
    if "summary" in out:
        out["avg_comparison"] = out.pop("summary")
    return _first(summary, out)


def trend(ctx: CoachContext, run_type: str | None = None, last_n: int = 6) -> dict[str, Any]:
    if ctx.history is None:
        return {"found": 0, "message": "Run history is not available."}
    out = progress_trend(ctx.history, run_type or None, last_n)
    if not out.get("runs_considered"):
        return _first(out.get("message", "No past runs stored."), out)
    rt = "" if out["run_type"] == "all" else f"{out['run_type']} "
    summary = (f"Your {rt}pace went from {out['first_avg_pace']} to {out['latest_avg_pace']} over the last "
               f"{out['runs_considered']} {rt}runs ({out['direction']}).")
    if "hr_change_bpm" in out:
        summary += f" Average heart rate changed by {out['hr_change_bpm']:+d} bpm."
    fr = out["fastest_run"]
    summary += f" Fastest stored run: {fr['date']} at {fr['avg_pace']}."
    return _first(summary, out)


def alerts(ctx: CoachContext) -> dict[str, Any]:
    if ctx.safety is None:
        return {"alerts": []}
    rec = ctx.safety.recent_alerts(5)
    out = {"count": len(ctx.safety.history), "alerts": [a.to_dict() for a in rec]}
    summary = (f"{out['count']} alert(s) so far. Latest: {rec[-1].message}" if rec else "No safety alerts so far.")
    return _first(summary, out)


# ------------------------------------------------------------------ builders
# One-line descriptions for the optimized variant: fewer prompt tokens = faster small-model calls.
COMPACT_DESCRIPTIONS = {
    "get_current_stats": "Live distance, time, current/average pace, heart rate, zone.",
    "get_splits": "Per-km splits; slowing down or speeding up.",
    "get_heart_rate_zones": "Heart rate vs target zone; slow down / hold / speed up advice.",
    "pace_for_goal": "Pace needed to finish target_distance_km in target_time_min minutes.",
    "compare_with_past_runs": "Compare this run with past runs (query e.g. 'my last run', 'last week').",
    "get_progress_trend": "Pace/heart-rate trend over past runs; fastest run. run_type optional.",
    "get_recent_alerts": "Heart-rate safety alerts so far.",
}


def make_tools(ctx: CoachContext, summaries: bool = True, compact: bool = False) -> list[BaseTool]:
    """summaries: include the ready-to-speak 'summary' field. compact: one-line tool descriptions."""

    def wrap(fn: Callable[..., dict[str, Any]]) -> Callable[..., str]:
        def inner(**kwargs: Any) -> str:
            out = fn(ctx, **{k: v for k, v in kwargs.items() if v is not None})
            if not summaries:
                out.pop("summary", None)
            return _j(out)

        return inner

    def get_current_stats() -> str:
        """Live stats for the current run: elapsed time, distance, current and average pace, heart rate,
        HR zone, last km split and the run goal. Use for 'how fast/far/long', 'what's my pace/heart rate'."""
        return wrap(current_stats)()

    def get_splits(last_n: int = 3) -> str:
        """Per-kilometre splits for the current run (most recent `last_n`), fastest/slowest km and
        whether the runner is slowing down or speeding up."""
        return wrap(splits)(last_n=last_n)

    def get_heart_rate_zones() -> str:
        """Current heart rate, HR zone, the zone bpm ranges, time spent in each zone, the target zone and
        whether to slow down / hold / speed up to stay in it. Use for zone 2 questions and effort advice."""
        return wrap(hr_zones)()

    def pace_for_goal_tool(target_distance_km: float | None = None, target_time_min: float | None = None) -> str:
        """Required pace to finish `target_distance_km` within `target_time_min` minutes, projected finish
        time at the current pace, and whether the runner is on track. Defaults to the run goal."""
        return wrap(pace_for_goal)(target_distance_km=target_distance_km, target_time_min=target_time_min)

    def compare_with_past_runs(query: str = "") -> str:
        """Retrieve similar past runs from history (vector search over run summaries) and compare them to
        the current run at the same distance: time difference, pace, heart rate. `query` describes which
        runs, e.g. 'my last run', 'easy runs last week', 'the windy tempo run'."""
        return wrap(past_runs)(query=query)

    def get_progress_trend(run_type: str | None = None) -> str:
        """Training progress over recent stored runs: pace and heart-rate change, direction (faster/slower),
        fastest and longest run. `run_type` optional: easy, tempo, long, intervals."""
        return wrap(trend)(run_type=run_type)

    def get_recent_alerts() -> str:
        """Heart-rate safety alerts raised so far during this run."""
        return wrap(alerts)()

    specs = [
        (get_current_stats, "get_current_stats"),
        (get_splits, "get_splits"),
        (get_heart_rate_zones, "get_heart_rate_zones"),
        (pace_for_goal_tool, "pace_for_goal"),
        (compare_with_past_runs, "compare_with_past_runs"),
        (get_progress_trend, "get_progress_trend"),
        (get_recent_alerts, "get_recent_alerts"),
    ]
    return [
        StructuredTool.from_function(fn, name=name, description=COMPACT_DESCRIPTIONS[name] if compact else fn.__doc__)
        for fn, name in specs
    ]
