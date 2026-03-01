"""EvalStore: persist evaluation runs as JSON files."""

from __future__ import annotations

from pathlib import Path

from agent_eval.models import EvaluationRun


class EvalStore:
    """Persist EvaluationRun objects as JSON files, mirroring TraceStore pattern."""

    def __init__(self, results_dir: str | Path = "eval_results") -> None:
        self._dir = Path(results_dir)

    def save(self, run: EvaluationRun) -> Path:
        """Save an evaluation run to JSON. Returns the file path."""
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"{run.eval_id}.json"
        path.write_text(run.model_dump_json(indent=2))
        return path

    def load(self, eval_id: str) -> EvaluationRun | None:
        """Load an evaluation run by ID. Returns None if not found."""
        path = self._dir / f"{eval_id}.json"
        if not path.exists():
            return None
        return EvaluationRun.model_validate_json(path.read_text())

    def list_runs(self) -> list[str]:
        """List all evaluation run IDs, sorted by modification time (newest first)."""
        if not self._dir.exists():
            return []
        files = sorted(self._dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [f.stem for f in files]

    def load_latest(self) -> EvaluationRun | None:
        """Load the most recently saved evaluation run."""
        runs = self.list_runs()
        if not runs:
            return None
        return self.load(runs[0])
