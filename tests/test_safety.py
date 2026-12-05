from speed_coach.hr_zones import HRZones
from speed_coach.safety import SafetyMonitor
from speed_coach.simulator import SimulatedRun
from speed_coach.telemetry import RunGoal, Sample


def run(profile, goal=None):
    z = HRZones(max_hr=195, resting_hr=60)
    m = SafetyMonitor(z, goal or RunGoal("easy", 2))
    alerts = []
    for s in SimulatedRun(profile, z).samples():
        alerts += m.check(s)
    return alerts


def test_easy_run_is_quiet():
    assert run("easy") == []


def test_spike_triggers_spike_and_critical():
    rules = [a.rule for a in run("hr_spike")]
    assert "hr_spike" in rules and "critical_hr" in rules


def test_zone_drift_nudges():
    alerts = run("zone_drift")
    assert alerts and all(a.rule == "above_target_zone" for a in alerts)
    assert all(a.level == "info" for a in alerts)


def test_dropout():
    assert [a.rule for a in run("dropout")] == ["hr_dropout"]


def test_critical_needs_hold_and_respects_cooldown():
    z = HRZones(max_hr=200)
    m = SafetyMonitor(z, RunGoal("intervals", None))
    fired = []
    for t in range(0, 100):
        fired += m.check(Sample(float(t), t * 4.0, 192))  # 96% of max
    crit = [a for a in fired if a.rule == "critical_hr"]
    assert crit[0].t >= 15  # held for 15 s first
    assert len(crit) == 3   # t=15, 45, 75 with a 30 s cooldown


def test_intervals_skip_zone5_warning():
    rules = {a.rule for a in run("intervals", RunGoal("intervals", None))}
    assert "zone5_sustained" not in rules
