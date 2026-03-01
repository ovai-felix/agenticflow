"""Tests for evaluation store persistence."""

from __future__ import annotations

from agent_eval.models import (
    BenchmarkQuery,
    EvaluationRun,
    ProviderAggregates,
    QueryCategory,
    SingleRunResult,
)
from agent_eval.store import EvalStore


def _make_run():
    run = EvaluationRun(
        queries=[
            BenchmarkQuery(
                query_id="q1",
                query="test query",
                category=QueryCategory.SIMPLE,
            )
        ],
        results=[
            SingleRunResult(
                query_id="q1",
                provider="claude",
                final_answer="answer",
                task_completion_score=0.8,
            )
        ],
        provider_aggregates={
            "claude": ProviderAggregates(provider="claude", total_runs=1)
        },
    )
    run.finalize()
    return run


class TestEvalStore:
    def test_save_and_load(self, tmp_path):
        store = EvalStore(results_dir=tmp_path)
        run = _make_run()
        store.save(run)

        loaded = store.load(run.eval_id)
        assert loaded is not None
        assert loaded.eval_id == run.eval_id
        assert len(loaded.queries) == 1
        assert len(loaded.results) == 1
        assert loaded.completed_at is not None

    def test_load_missing_returns_none(self, tmp_path):
        store = EvalStore(results_dir=tmp_path)
        assert store.load("nonexistent") is None

    def test_list_runs(self, tmp_path):
        store = EvalStore(results_dir=tmp_path)
        run1 = _make_run()
        run2 = _make_run()
        store.save(run1)
        store.save(run2)

        ids = store.list_runs()
        assert len(ids) == 2
        assert run1.eval_id in ids
        assert run2.eval_id in ids

    def test_list_runs_empty_dir(self, tmp_path):
        store = EvalStore(results_dir=tmp_path / "nonexistent")
        assert store.list_runs() == []

    def test_load_latest(self, tmp_path):
        store = EvalStore(results_dir=tmp_path)
        run1 = _make_run()
        store.save(run1)
        run2 = _make_run()
        store.save(run2)

        latest = store.load_latest()
        assert latest is not None
        # Latest should be one of the two saved runs
        assert latest.eval_id in {run1.eval_id, run2.eval_id}

    def test_load_latest_empty(self, tmp_path):
        store = EvalStore(results_dir=tmp_path / "empty")
        assert store.load_latest() is None

    def test_save_creates_directory(self, tmp_path):
        nested = tmp_path / "deep" / "nested" / "dir"
        store = EvalStore(results_dir=nested)
        run = _make_run()
        path = store.save(run)
        assert path.exists()

    def test_roundtrip_preserves_aggregates(self, tmp_path):
        store = EvalStore(results_dir=tmp_path)
        run = _make_run()
        store.save(run)

        loaded = store.load(run.eval_id)
        assert "claude" in loaded.provider_aggregates
        assert loaded.provider_aggregates["claude"].total_runs == 1
