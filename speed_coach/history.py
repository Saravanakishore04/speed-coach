"""Past-run memory: ChromaDB vector store + numeric comparisons (RAG).

Each finished run is stored as a natural-language summary (embedded for semantic
retrieval, e.g. "my long runs at the lake" or "the windy tempo last week") with
its numbers kept in metadata. Retrieval narrows down *which* runs are relevant;
the comparison maths is then done in Python on the metadata, so the agent gets
exact numbers instead of asking the LLM to do arithmetic over prose.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, Sequence

from .telemetry import RunSession, RunSnapshot
from .units import fmt_duration, fmt_pace

log = logging.getLogger(__name__)

SAMPLE_RUNS_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_runs.json"


# --------------------------------------------------------------------------- model
@dataclass
class RunSummary:
    run_id: str
    date: str                      # ISO date, e.g. 2026-11-20
    run_type: str                  # easy | tempo | long | intervals | race
    distance_km: float
    duration_s: float
    avg_hr: float | None = None
    max_hr: float | None = None
    split_paces: list[float] = field(default_factory=list)   # s/km for each full km
    zone_pct: dict[str, float] = field(default_factory=dict)  # "z2": 81.0 ...
    location: str = "lake loop"
    notes: str = ""

    @property
    def avg_pace_s_per_km(self) -> float:
        return self.duration_s / self.distance_km if self.distance_km else 0.0

    @property
    def day(self) -> date:
        return date.fromisoformat(self.date)

    def time_at_km(self, km: float) -> float | None:
        """Elapsed seconds when this run passed `km`, from its splits (None if it was shorter)."""
        if km > self.distance_km + 1e-6:
            return None
        full = int(km)
        paces = self.split_paces or [self.avg_pace_s_per_km] * math.ceil(self.distance_km)
        t = sum(paces[:full]) if full <= len(paces) else sum(paces) + (full - len(paces)) * self.avg_pace_s_per_km
        frac = km - full
        if frac > 0:
            nxt = paces[full] if full < len(paces) else self.avg_pace_s_per_km
            t += frac * nxt
        return t

    def to_document(self) -> str:
        dom = ""
        if self.zone_pct:
            z, pct = max(self.zone_pct.items(), key=lambda kv: kv[1])
            dom = f" Mostly {z.replace('z', 'zone ')} ({pct:.0f}% of the time)."
        hr = f", average heart rate {self.avg_hr:.0f} bpm (max {self.max_hr:.0f})" if self.avg_hr else ""
        weekday = self.day.strftime("%A")
        return (
            f"{self.run_type.capitalize()} run on {weekday} {self.date} at the {self.location}: "
            f"{self.distance_km:.2f} km in {fmt_duration(self.duration_s)}, average pace "
            f"{fmt_pace(self.avg_pace_s_per_km)} /km{hr}.{dom} Notes: {self.notes or 'none'}."
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "date": self.date,
            "date_ord": int(self.date.replace("-", "")),
            "run_type": self.run_type,
            "distance_km": float(self.distance_km),
            "duration_s": float(self.duration_s),
            "avg_pace_s_per_km": float(self.avg_pace_s_per_km),
            "avg_hr": float(self.avg_hr) if self.avg_hr is not None else -1.0,
            "max_hr": float(self.max_hr) if self.max_hr is not None else -1.0,
            "split_paces": json.dumps([round(p, 1) for p in self.split_paces]),
            "zone_pct": json.dumps(self.zone_pct),
            "location": self.location,
            "notes": self.notes,
        }

    @classmethod
    def from_metadata(cls, m: dict[str, Any]) -> "RunSummary":
        return cls(
            run_id=m["run_id"],
            date=m["date"],
            run_type=m["run_type"],
            distance_km=float(m["distance_km"]),
            duration_s=float(m["duration_s"]),
            avg_hr=None if m.get("avg_hr", -1) < 0 else float(m["avg_hr"]),
            max_hr=None if m.get("max_hr", -1) < 0 else float(m["max_hr"]),
            split_paces=json.loads(m.get("split_paces") or "[]"),
            zone_pct=json.loads(m.get("zone_pct") or "{}"),
            location=m.get("location", ""),
            notes=m.get("notes", ""),
        )

    def brief(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "type": self.run_type,
            "distance_km": round(self.distance_km, 2),
            "time": fmt_duration(self.duration_s),
            "avg_pace": f"{fmt_pace(self.avg_pace_s_per_km)} /km",
            "avg_hr": round(self.avg_hr) if self.avg_hr else None,
            "notes": self.notes,
        }

    @classmethod
    def from_session(
        cls, session: RunSession, run_id: str | None = None, notes: str = "", location: str = "lake loop"
    ) -> "RunSummary":
        snap = session.snapshot()
        stats = session.hr_stats()
        total = sum(snap.zone_time_s.values()) or 1.0
        return cls(
            run_id=run_id or f"run-{snap.started_at:%Y%m%d-%H%M%S}",
            date=snap.started_at.date().isoformat(),
            run_type=snap.goal.run_type,
            distance_km=round(snap.distance_km, 3),
            duration_s=round(snap.elapsed_s, 1),
            avg_hr=round(stats["avg_hr"], 1) if stats["avg_hr"] else None,
            max_hr=stats["max_hr"],
            split_paces=[round(sp.pace_s_per_km, 1) for sp in snap.splits],
            zone_pct={f"z{z}": round(100 * t / total, 1) for z, t in snap.zone_time_s.items() if z > 0 and t > 0},
            location=location,
            notes=notes,
        )


# ---------------------------------------------------------------------- embeddings
class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


_STOPWORDS = set(
    "a an the and or of on at in to for with my me i is was it this that run runs km bpm average pace "
    "heart rate time notes none mostly zone max how what did do compare compared usual".split()
)


def _stem(tok: str) -> str:
    """Tiny suffix stripper so 'rainy'/'rain', 'intervals'/'interval' collide."""
    for suf in ("ing", "ies", "es", "s", "y"):
        if len(tok) > 4 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


class HashingEmbedder:
    """Offline, dependency-free embedding: signed feature hashing of words + bigrams.

    Good enough for keyword-ish retrieval ("tempo", "windy", "long run") and fully
    deterministic for tests. Swap in SentenceTransformerEmbedder for real semantics.
    """

    name = "hashing-384"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = [_stem(t) for t in re.findall(r"[a-z]+", text.lower()) if t not in _STOPWORDS]
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._m = SentenceTransformer(model)
        self.name = f"st-{model}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self._m.encode(list(texts), normalize_embeddings=True).tolist()


def default_embedder() -> Embedder:
    choice = os.getenv("SPEED_COACH_EMBEDDER", "auto").lower()
    if choice in ("auto", "st", "sentence-transformers"):
        try:
            return SentenceTransformerEmbedder(os.getenv("SPEED_COACH_ST_MODEL", "all-MiniLM-L6-v2"))
        except Exception as e:  # not installed / no network for the model download
            if choice != "auto":
                raise
            log.info("sentence-transformers unavailable (%s); using hashing embedder", e)
    return HashingEmbedder()


# --------------------------------------------------------------------------- store
class RunHistoryStore:
    def __init__(self, path: str | Path | None = None, embedder: Embedder | None = None, collection: str = "runs"):
        import chromadb

        self.embedder = embedder or default_embedder()
        if path:
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
            name = f"{collection}_{self.embedder.name}".replace(".", "_")
        else:
            self._client = chromadb.EphemeralClient()
            name = f"{collection}_{uuid.uuid4().hex[:8]}"
        self._col = self._client.get_or_create_collection(
            name=name[:60], embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    # ---- write
    def add_runs(self, runs: Sequence[RunSummary]) -> None:
        if not runs:
            return
        docs = [r.to_document() for r in runs]
        self._col.upsert(
            ids=[r.run_id for r in runs],
            documents=docs,
            metadatas=[r.to_metadata() for r in runs],
            embeddings=self.embedder.embed(docs),
        )

    def add_run(self, run: RunSummary) -> None:
        self.add_runs([run])

    def seed_samples(self, path: Path = SAMPLE_RUNS_PATH) -> int:
        runs = load_runs_json(path)
        self.add_runs(runs)
        return len(runs)

    # ---- read
    def count(self) -> int:
        return self._col.count()

    def all_runs(self, run_type: str | None = None) -> list[RunSummary]:
        where = {"run_type": run_type} if run_type else None
        got = self._col.get(where=where, include=["metadatas"])
        runs = [RunSummary.from_metadata(m) for m in got["metadatas"] or []]
        return sorted(runs, key=lambda r: r.date)

    def search(
        self,
        query: str,
        n: int = 3,
        run_type: str | None = None,
        until: str | None = None,
        after: str | None = None,
        recency_weight: float = 0.3,
    ) -> list[tuple[RunSummary, float]]:
        """Hybrid retrieval: vector similarity + metadata filters, re-ranked with a recency prior.

        Returns (run, similarity) pairs, best first.
        """
        total = self.count()
        if total == 0:
            return []
        clauses: list[dict[str, Any]] = []
        if run_type:
            clauses.append({"run_type": run_type})
        if until:  # inclusive: runs earlier the same day still count
            clauses.append({"date_ord": {"$lte": int(until.replace("-", ""))}})
        if after:
            clauses.append({"date_ord": {"$gte": int(after.replace("-", ""))}})
        where: dict[str, Any] | None = None
        if len(clauses) == 1:
            where = clauses[0]
        elif clauses:
            where = {"$and": clauses}
        res = self._col.query(
            query_embeddings=self.embedder.embed([query]),
            n_results=min(max(n * 4, 8), total),
            where=where,
            include=["metadatas", "distances"],
        )
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        cands = [(RunSummary.from_metadata(m), 1.0 - float(d)) for m, d in zip(metas, dists)]
        if not cands:
            return []
        newest = max(r.day for r, _ in cands)
        def score(item: tuple[RunSummary, float]) -> float:
            run, sim = item
            recency = max(0.0, 1.0 - (newest - run.day).days / 60.0)
            return (1 - recency_weight) * sim + recency_weight * recency
        return sorted(cands, key=score, reverse=True)[:n]


# --------------------------------------------------------------------- comparisons
_TYPE_WORDS = {
    "easy": "easy",
    "recovery": "easy",
    "zone 2": "easy",
    "tempo": "tempo",
    "threshold": "tempo",
    "long": "long",
    "interval": "intervals",
    "race": "race",
}


def infer_run_type(query: str) -> str | None:
    q = query.lower()
    for word, t in _TYPE_WORDS.items():
        if word in q:
            return t
    return None


def time_hint(query: str, today: str, n: int) -> tuple[str | None, int]:
    """Map phrases like 'last week' / 'my last run' to a date lower bound and result count."""
    q = query.lower()
    d = date.fromisoformat(today)
    if re.search(r"\b(last|previous|latest) (run|time|one)\b", q):
        return None, 1
    if "yesterday" in q:
        return (d - timedelta(days=1)).isoformat(), n
    if "last week" in q or "past week" in q or "this week" in q:
        return (d - timedelta(days=10)).isoformat(), n
    if "last month" in q or "past month" in q:
        return (d - timedelta(days=35)).isoformat(), n
    return None, n


def compare_to_history(
    snap: RunSnapshot, store: RunHistoryStore, query: str = "", n: int = 3, today: str | None = None
) -> dict[str, Any]:
    """Retrieve relevant past runs and compare them with the live run at the same distance."""
    run_type = infer_run_type(query) or snap.goal.run_type
    q = query or f"{run_type} run around {max(snap.distance_km, 3):.0f} km"
    today = today or snap.started_at.date().isoformat()
    after, n = time_hint(query, today, n)
    hits = store.search(q, n=n, run_type=run_type, until=today, after=after)
    if not hits:  # widen: any type
        hits = store.search(q, n=n, until=today, after=after)
    if not hits:
        return {"found": 0, "message": "No past runs stored yet."}

    km = snap.distance_km
    rows, deltas, hr_deltas = [], [], []
    for run, sim in hits:
        row = run.brief()
        row["similarity"] = round(sim, 3)
        t_then = run.time_at_km(km) if km >= 0.2 else None
        if t_then is not None:
            delta = snap.elapsed_s - t_then  # negative = faster now
            row["time_at_this_distance"] = fmt_duration(t_then)
            row["now_vs_then_s"] = round(delta)
            deltas.append(delta)
        if run.avg_hr and snap.heart_rate:
            hr_deltas.append(snap.heart_rate - run.avg_hr)
        rows.append(row)

    out: dict[str, Any] = {
        "found": len(rows),
        "compared_run_type": run_type,
        "current_distance_km": round(km, 2),
        "current_elapsed": fmt_duration(snap.elapsed_s),
        "current_avg_pace": f"{fmt_pace(snap.avg_pace_s_per_km)} /km",
        "runs": rows,
    }
    if deltas:
        avg_delta = sum(deltas) / len(deltas)
        out["avg_now_vs_then_s"] = round(avg_delta)
        out["summary"] = (
            f"At {km:.2f} km you are {abs(round(avg_delta))} seconds "
            f"{'ahead of' if avg_delta < 0 else 'behind'} the average of {len(deltas)} similar past runs."
        )
        most_recent = max((r for r, _ in hits if r.time_at_km(km) is not None), key=lambda r: r.date)
        d_recent = snap.elapsed_s - (most_recent.time_at_km(km) or 0)
        out["vs_most_recent"] = {
            "date": most_recent.date,
            "now_vs_then_s": round(d_recent),
            "summary": f"{abs(round(d_recent))} seconds {'faster' if d_recent < 0 else 'slower'} than on {most_recent.date}",
        }
    if hr_deltas:
        out["hr_vs_their_avg_bpm"] = round(sum(hr_deltas) / len(hr_deltas))
    return out


def progress_trend(store: RunHistoryStore, run_type: str | None = None, last_n: int = 6) -> dict[str, Any]:
    runs = store.all_runs(run_type)
    if not runs:
        return {"found": 0, "message": "No past runs stored yet."}
    recent = runs[-last_n:]
    first, last = recent[0], recent[-1]
    days = max(1, (last.day - first.day).days)
    pace_change = last.avg_pace_s_per_km - first.avg_pace_s_per_km
    out: dict[str, Any] = {
        "run_type": run_type or "all",
        "runs_considered": len(recent),
        "from": first.date,
        "to": last.date,
        "first_avg_pace": f"{fmt_pace(first.avg_pace_s_per_km)} /km",
        "latest_avg_pace": f"{fmt_pace(last.avg_pace_s_per_km)} /km",
        "pace_change_s_per_km": round(pace_change),
        "pace_change_per_week_s": round(pace_change / days * 7, 1),
        "direction": "faster" if pace_change < -2 else ("slower" if pace_change > 2 else "about the same"),
        "runs": [r.brief() for r in recent],
    }
    if first.avg_hr and last.avg_hr:
        out["first_avg_hr"] = round(first.avg_hr)
        out["latest_avg_hr"] = round(last.avg_hr)
        out["hr_change_bpm"] = round(last.avg_hr - first.avg_hr)
    best = min(runs, key=lambda r: r.avg_pace_s_per_km)
    longest = max(runs, key=lambda r: r.distance_km)
    out["fastest_run"] = best.brief()
    out["longest_run"] = longest.brief()
    out["total_runs_stored"] = len(runs)
    return out


# --------------------------------------------------------------------------- io
def load_runs_json(path: str | Path) -> list[RunSummary]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [RunSummary(**d) for d in data]


def save_runs_json(runs: Sequence[RunSummary], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(r) for r in runs], indent=2), encoding="utf-8")


def today_iso() -> str:
    return datetime.now().date().isoformat()
