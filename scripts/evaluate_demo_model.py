from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from avsyncformer.evaluation import build_result_frames, evaluate_split, load_model_from_checkpoint, save_result_frames, write_results_database
from avsyncformer.io_utils import load_npz, save_json
from avsyncformer.paths import ensure_project_dirs


def _checkpoint_exists(root: Path) -> bool:
    return (root / "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt").exists()


def main() -> None:
    ensure_project_dirs(ROOT)
    if not _checkpoint_exists(ROOT):
        from train_demo_model import main as train_demo_model_main

        train_demo_model_main()
    checkpoint_path = ROOT / "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt"
    model, _, checkpoint_payload, device = load_model_from_checkpoint(checkpoint_path)
    miracl_arrays = load_npz(ROOT / "data/processed/npy/miracl_vc1_demo_samples.npz")
    lrw_arrays = load_npz(ROOT / "data/processed/npy/lrw_demo_samples.npz")
    crema_arrays = load_npz(ROOT / "data/processed/npy/crema_d_demo_samples.npz")
    split_metrics = {
        "MIRACL-VC1": evaluate_split(
            model,
            {
                "audio": miracl_arrays["audio"][10:12],
                "reference": miracl_arrays["reference"][10:12],
                "target": miracl_arrays["target"][10:12],
                "negative_audio": miracl_arrays["negative_audio"][10:12],
                "sample_id": miracl_arrays["sample_id"][10:12],
                "dataset_name": miracl_arrays["dataset_name"][10:12],
                "split_name": np.asarray(["test", "test"], dtype="U"),
            },
            device=device,
        )["metrics"],
        "LRW": evaluate_split(model, lrw_arrays, device=device)["metrics"],
        "CREMA-D": evaluate_split(model, crema_arrays, device=device)["metrics"],
    }
    result_frames = build_result_frames(split_metrics)
    save_result_frames(result_frames, ROOT / "artifacts/results")
    write_results_database(result_frames, ROOT / "artifacts/databases/avsyncformer_results.sqlite")
    save_json(ROOT / "artifacts/results/evaluation_summary.json", {"checkpoint_epoch": checkpoint_payload["epoch"], "demo_metrics": split_metrics})


if __name__ == "__main__":
    main()
