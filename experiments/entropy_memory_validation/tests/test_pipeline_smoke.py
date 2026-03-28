import json
from pathlib import Path

from entropy_validation.runner import run_validation


def test_run_validation_smoke(tmp_path: Path) -> None:
    exp_root = Path.cwd()
    workspace_root = exp_root.parents[1]
    config = exp_root / "configs" / "validation_config.json"
    out = tmp_path / "out"
    result = run_validation(config, out, workspace_root)
    assert Path(result["results_summary_path"]).exists()
    summary = json.loads(Path(result["results_summary_path"]).read_text())
    assert len(summary["figures"]) >= 1
    assert len(summary["tables"]) >= 3
