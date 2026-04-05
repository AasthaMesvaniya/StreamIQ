from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, relative_script: str) -> None:
    print(f"\n==> {label}")
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / relative_script)],
        check=True,
        cwd=PROJECT_ROOT,
    )


def main() -> None:
    run_step("Preparing datasets", "src/data/prepare.py")
    run_step("Training sentiment model", "src/models/sentiment.py")
    run_step("Training recommendation model", "src/models/recommender.py")
    run_step("Training popularity model", "src/models/popularity.py")
    run_step("Training anomaly detector", "src/models/anomaly.py")
    print("\nAll training steps finished successfully.")


if __name__ == "__main__":
    main()
