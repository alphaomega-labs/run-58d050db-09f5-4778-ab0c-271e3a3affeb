from __future__ import annotations

import argparse
import json
from pathlib import Path

from entropy_validation.runner import run_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run entropy-aware memory validation experiments.")
    parser.add_argument("--config", type=Path, required=True, help="Path to JSON config.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for reports/logs.")
    parser.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[2], help="Workspace root.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_validation(args.config, args.output_dir, args.workspace_root)
    out = args.output_dir / "reports" / "run_manifest.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("progress: 100%")
    print(f"manifest={out}")


if __name__ == "__main__":
    main()
