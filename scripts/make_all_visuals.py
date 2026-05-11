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

from avsyncformer.paths import ensure_project_dirs
from avsyncformer.visualization import FIGURE_FILES, make_all_visuals


def _required_artifacts_exist(root: Path) -> bool:
    required = [
        root / "data/processed/npy/miracl_vc1_demo_samples.npz",
        root / "data/processed/npy/lrw_demo_samples.npz",
        root / "data/processed/npy/crema_d_demo_samples.npz",
        root / "artifacts/results/model_scores.csv",
        root / "artifacts/results/reconstruction_scores.csv",
        root / "artifacts/results/synchronization_scores.csv",
        root / "artifacts/results/temporal_scores.csv",
        root / "artifacts/results/ablation_scores.csv",
        root / "artifacts/results/cross_dataset_scores.csv",
        root / "artifacts/results/demo_predictions.npy",
        root / "artifacts/arrays/demo_generated_sequence.npy",
        root / "artifacts/arrays/demo_target_sequence.npy",
        root / "artifacts/hdf5/demo_predictions.h5",
        root / "artifacts/hdf5/demo_avsyncformer_batch.h5",
        root / "artifacts/databases/avsyncformer_results.sqlite",
    ]
    return all(path.exists() for path in required)


def _ensure_prerequisites(root: Path) -> None:
    if _required_artifacts_exist(root):
        return
    from build_demo_data import main as build_demo_data_main
    from create_artifacts import main as create_artifacts_main
    from evaluate_demo_model import main as evaluate_demo_model_main
    from train_demo_model import main as train_demo_model_main

    build_demo_data_main()
    train_demo_model_main()
    evaluate_demo_model_main()
    create_artifacts_main()


def main() -> None:
    ensure_project_dirs(ROOT)
    _ensure_prerequisites(ROOT)
    make_all_visuals(ROOT)
    for figure_name in FIGURE_FILES:
        if not (ROOT / "artifacts/figures" / figure_name).exists():
            raise FileNotFoundError(f"Missing visualization output: {figure_name}")


if __name__ == "__main__":
    main()
