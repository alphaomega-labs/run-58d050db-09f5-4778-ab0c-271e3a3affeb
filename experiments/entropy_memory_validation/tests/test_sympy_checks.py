from pathlib import Path

from entropy_validation.sympy_checks import run_sympy_audit


def test_sympy_audit_outputs(tmp_path: Path) -> None:
    out = run_sympy_audit(tmp_path)
    assert Path(out["jsonl_path"]).exists()
    assert Path(out["theorem_table_path"]).exists()
    assert Path(out["report_path"]).exists()
