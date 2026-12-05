import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("SPEED_COACH_EMBEDDER", "hash")

from speed_coach.history import HashingEmbedder, RunHistoryStore  # noqa: E402
from speed_coach.hr_zones import HRZones  # noqa: E402
from speed_coach.safety import SafetyMonitor  # noqa: E402
from speed_coach.simulator import SimulatedRun  # noqa: E402
from speed_coach.telemetry import RunGoal, RunSession  # noqa: E402
from speed_coach.tools import CoachContext  # noqa: E402

RUN_DATE = datetime(2026, 11, 26, 7, 0)


@pytest.fixture
def zones():
    return HRZones(max_hr=195, resting_hr=60)


@pytest.fixture
def history():
    h = RunHistoryStore(embedder=HashingEmbedder())
    h.seed_samples()
    return h


def make_ctx(zones, history, profile="easy", minutes=20, goal=None):
    goal = goal or RunGoal("easy", 2)
    session = RunSession(zones, goal, started_at=RUN_DATE)
    safety = SafetyMonitor(zones, goal)
    for s in SimulatedRun(profile, zones).samples(until_s=minutes * 60):
        session.add_sample(s)
        safety.check(s)
    return CoachContext(session, history, safety, today="2026-11-26")


@pytest.fixture
def ctx(zones, history):
    return make_ctx(zones, history)
