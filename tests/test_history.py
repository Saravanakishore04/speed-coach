from speed_coach.history import HashingEmbedder, RunHistoryStore, RunSummary, compare_to_history, progress_trend, time_hint


def test_seed_and_list(history):
    runs = history.all_runs()
    assert len(runs) == 16
    assert runs == sorted(runs, key=lambda r: r.date)
    assert {r.run_type for r in runs} == {"easy", "tempo", "long"}


def test_semantic_search_respects_filters(history):
    hits = history.search("long run at the lake", n=3, run_type="long")
    assert hits and all(r.run_type == "long" for r, _ in hits)
    hits = history.search("easy", n=5, until="2026-10-10")
    assert all(r.date <= "2026-10-10" for r, _ in hits)


def test_time_at_km():
    r = RunSummary("x", "2026-11-01", "easy", 3.5, 1050, split_paces=[300, 300, 300])
    assert r.time_at_km(2.0) == 600
    assert r.time_at_km(3.5) == 1050
    assert r.time_at_km(4.0) is None


def test_compare_last_run(ctx):
    out = compare_to_history(ctx.session.snapshot(), ctx.history, "how am I doing vs my last run", today="2026-11-26")
    assert out["found"] == 1
    assert out["runs"][0]["date"] == "2026-11-19"  # most recent easy run
    assert "now_vs_then_s" in out["runs"][0]


def test_time_hint():
    assert time_hint("compared to last week", "2026-11-26", 3) == ("2026-11-16", 3)
    assert time_hint("my last run", "2026-11-26", 3) == (None, 1)


def test_trend_detects_improvement(history):
    t = progress_trend(history, "easy")
    assert t["direction"] == "faster"
    assert t["pace_change_s_per_km"] < 0


def test_persistence_roundtrip(tmp_path):
    a = RunHistoryStore(path=tmp_path, embedder=HashingEmbedder())
    a.add_run(RunSummary("r1", "2026-11-20", "easy", 5.0, 1900, avg_hr=140, max_hr=150, split_paces=[380] * 5))
    b = RunHistoryStore(path=tmp_path, embedder=HashingEmbedder())
    assert b.count() == 1 and b.all_runs()[0].avg_hr == 140
