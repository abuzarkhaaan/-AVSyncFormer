from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from avsyncformer.config import load_config
from avsyncformer.io_utils import load_csv, load_npz, load_torch
from avsyncformer.model import SmallAVSyncFormer
from avsyncformer.visualization import FIGURE_FILES


_READY = False


def _load_script_main(script_name: str):
    script_path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"script_{script_name.replace('.', '_')}", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.main


def _ensure_repository_outputs() -> None:
    global _READY
    if _READY:
        return
    build_demo_data_main = _load_script_main("build_demo_data.py")
    train_demo_model_main = _load_script_main("train_demo_model.py")
    evaluate_demo_model_main = _load_script_main("evaluate_demo_model.py")
    create_artifacts_main = _load_script_main("create_artifacts.py")
    make_all_visuals_main = _load_script_main("make_all_visuals.py")
    build_demo_data_main()
    train_demo_model_main()
    evaluate_demo_model_main()
    create_artifacts_main()
    make_all_visuals_main()
    _READY = True


def test_config_loads() -> None:
    default_config = load_config(ROOT / "configs/default.yaml")
    demo_config = load_config(ROOT / "configs/demo.yaml")
    assert default_config.project_name == "Small AVSyncFormer"
    assert demo_config.project_name == "Small AVSyncFormer Demo"
    assert demo_config.epochs == 2


def test_synthetic_processed_data_exists_or_can_be_created() -> None:
    _ensure_repository_outputs()
    arrays = load_npz(ROOT / "data/processed/npy/miracl_vc1_demo_samples.npz")
    assert arrays["audio"].shape[1:] == (29, 80)
    assert arrays["reference"].shape[1:] == (96, 96, 3)
    assert arrays["target"].shape[1:] == (29, 96, 96, 3)
    assert arrays["negative_audio"].shape[1:] == (4, 29, 80)


def test_model_forward_pass_shape() -> None:
    _ensure_repository_outputs()
    config = load_config(ROOT / "configs/demo.yaml")
    arrays = load_npz(ROOT / "data/processed/npy/miracl_vc1_demo_samples.npz")
    model = SmallAVSyncFormer(config)
    audio = torch.from_numpy(arrays["audio"][:2].astype(np.float32))
    reference = torch.from_numpy(np.transpose(arrays["reference"][:2].astype(np.float32), (0, 3, 1, 2)))
    negative_audio = torch.from_numpy(arrays["negative_audio"][:2].astype(np.float32))
    outputs = model(audio, reference, negative_audio=negative_audio)
    assert outputs["generated_frames"].shape == (2, 29, 3, 96, 96)


def test_result_csv_files_have_expected_columns() -> None:
    _ensure_repository_outputs()
    model_scores = load_csv(ROOT / "artifacts/results/model_scores.csv")
    reconstruction_scores = load_csv(ROOT / "artifacts/results/reconstruction_scores.csv")
    synchronization_scores = load_csv(ROOT / "artifacts/results/synchronization_scores.csv")
    temporal_scores = load_csv(ROOT / "artifacts/results/temporal_scores.csv")
    ablation_scores = load_csv(ROOT / "artifacts/results/ablation_scores.csv")
    cross_dataset_scores = load_csv(ROOT / "artifacts/results/cross_dataset_scores.csv")
    assert {"model_name", "final_score", "reconstruction_score", "synchronization_score", "temporal_score"}.issubset(model_scores.columns)
    assert {"model_name", "dataset_name", "ssim", "psnr"}.issubset(reconstruction_scores.columns)
    assert {"model_name", "sync_score", "correlation", "shifted_pair_accuracy"}.issubset(synchronization_scores.columns)
    assert {"model_name", "temporal_score", "temporal_smoothness_error", "flicker_index", "motion_consistency_error"}.issubset(temporal_scores.columns)
    assert {"variant_name", "removed_component", "psnr", "ssim", "sync_score", "temporal_error", "final_score", "score_drop"}.issubset(ablation_scores.columns)
    assert {"model_name", "train_dataset", "test_dataset", "psnr", "ssim", "synchronization_score", "temporal_score", "final_score"}.issubset(cross_dataset_scores.columns)


def test_sqlite_database_has_expected_tables() -> None:
    _ensure_repository_outputs()
    with sqlite3.connect(ROOT / "artifacts/databases/avsyncformer_results.sqlite") as connection:
        result_tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    with sqlite3.connect(ROOT / "data/processed/sqlite/demo_dataset_index.sqlite") as connection:
        dataset_tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"experiments", "metrics", "ablations", "cross_dataset"}.issubset(result_tables)
    assert {"dataset_samples"}.issubset(dataset_tables)


def test_every_required_visual_exists_after_running_make_all_visuals() -> None:
    _ensure_repository_outputs()
    for figure_name in FIGURE_FILES:
        figure_path = ROOT / "artifacts/figures" / figure_name
        assert figure_path.exists()
        assert figure_path.stat().st_size > 0


def test_pytorch_checkpoint_contains_required_keys() -> None:
    _ensure_repository_outputs()
    checkpoint = load_torch(ROOT / "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt")
    assert {"model_state_dict", "config", "epoch", "metrics"}.issubset(checkpoint.keys())
