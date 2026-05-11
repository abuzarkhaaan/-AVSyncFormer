from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from avsyncformer.config import load_config
from avsyncformer.paths import ensure_project_dirs
from avsyncformer.training import run_demo_training


def _processed_data_exists(root: Path) -> bool:
    required = [
        root / "data/processed/npy/miracl_vc1_demo_samples.npz",
        root / "data/processed/npy/lrw_demo_samples.npz",
        root / "data/processed/npy/crema_d_demo_samples.npz",
    ]
    return all(path.exists() for path in required)


def main() -> None:
    ensure_project_dirs(ROOT)
    if not _processed_data_exists(ROOT):
        from build_demo_data import main as build_demo_data_main

        build_demo_data_main()
    config = load_config(ROOT / "configs/demo.yaml")
    run_demo_training(config, ROOT)


if __name__ == "__main__":
    main()
