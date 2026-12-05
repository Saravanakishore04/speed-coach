import pytest

from speed_coach.announcer import Announcer
from speed_coach.hr_zones import HRZones
from speed_coach.telemetry import RunGoal, RunSession, Sample
from speed_coach.units import fmt_duration, fmt_pace, parse_clock, to_speech


def test_formatting():
    assert fmt_pace(342) == "5:42"
    assert fmt_pace(None) == "--:--"
    assert fmt_duration(1870) == "31:10"
    assert fmt_duration(3723) == "1:02:03"
    assert parse_clock("5:42") == 342


def test_to_speech():
    s = to_speech("Pace 5:42 /km, 148 bpm, 3.2 km, zone 2 (117-136 bpm), 1:02:03")
    assert "5 minutes 42 per kilometre" in s
    assert "148 beats per minute" in s
    assert "3.2 kilometres" in s
    assert "117 to 136" in s
    assert "1 hour 2 minutes 3 seconds" in s


def test_zones_percent_max_and_karvonen():
    z = HRZones(max_hr=200, resting_hr=50)
    assert z.range_for(2) == (120, 140)
    assert z.zone_for(130) == 2 and z.zone_for(95) == 0 and z.zone_for(199) == 5
    k = HRZones(max_hr=200, resting_hr=50, method="karvonen")
    assert k.range_for(2) == (140, 155)
    assert HRZones.from_age(22).max_hr == 198


def _steady(session, pace=300.0, seconds=700, hr=140):
    for t in range(seconds + 1):
        session.add_sample(Sample(float(t), t * 1000.0 / pace, hr))


def test_splits_and_pace():
    s = RunSession(HRZones(), RunGoal())
    _steady(s, pace=300, seconds=700)  # 5:00/km for 700 s -> 2.33 km
    snap = s.snapshot()
    assert len(snap.splits) == 2
    assert snap.splits[0].pace_s_per_km == pytest.approx(300, abs=0.5)
    assert snap.current_pace_s_per_km == pytest.approx(300, abs=1)
    assert snap.avg_pace_s_per_km == pytest.approx(300, abs=1)
    assert snap.distance_km == pytest.approx(2.333, abs=0.01)
    assert snap.hr_zone == 3


def test_stationary_has_no_current_pace():
    s = RunSession()
    for t in range(60):
        s.add_sample(Sample(float(t), 500.0, 100))
    assert s.snapshot().current_pace_s_per_km is None


def test_out_of_order_samples_ignored():
    s = RunSession()
    s.add_sample(Sample(10.0, 30.0, 120))
    s.add_sample(Sample(5.0, 10.0, 120))
    assert len(s.samples()) == 1


def test_announcer_every_km():
    s = RunSession()
    a = Announcer(every_km=1.0)
    msgs = []
    for t in range(0, 700):
        new = s.add_sample(Sample(float(t), t * 1000.0 / 300, 140))
        msgs += a.check(s.snapshot(), new)
    assert len(msgs) == 2
    assert msgs[0].startswith("Kilometre 1 in 5:00")
