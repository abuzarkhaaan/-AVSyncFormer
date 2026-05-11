from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from avsyncformer.config import load_config
from avsyncformer.io_utils import load_csv, load_torch, save_json


REQUIRED_PROJECT_FILES = [
    "README.md",
    "docs/repository_overview.md",
    "docs/reproducibility.md",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",
    "LICENSE",
    "configs/default.yaml",
    "configs/demo.yaml",
    "src/avsyncformer/__init__.py",
    "src/avsyncformer/config.py",
    "src/avsyncformer/paths.py",
    "src/avsyncformer/seed.py",
    "src/avsyncformer/io_utils.py",
    "src/avsyncformer/metrics.py",
    "src/avsyncformer/synthetic_data.py",
    "src/avsyncformer/preprocessing.py",
    "src/avsyncformer/model.py",
    "src/avsyncformer/losses.py",
    "src/avsyncformer/training.py",
    "src/avsyncformer/evaluation.py",
    "src/avsyncformer/visualization.py",
    "scripts/initialize_repository.py",
    "scripts/create_artifacts.py",
    "scripts/build_demo_data.py",
    "scripts/train_demo_model.py",
    "scripts/evaluate_demo_model.py",
    "scripts/make_all_visuals.py",
    "scripts/validate_repository.py",
    "tests/test_config.py",
    "tests/test_synthetic_data.py",
    "tests/test_model_forward.py",
    "tests/test_metrics.py",
    "tests/test_visual_outputs.py",
    "tests/test_repository_outputs.py",
]

REQUIRED_DATA_FILES = [
    "data/processed/npy/miracl_vc1_demo_samples.npz",
    "data/processed/npy/lrw_demo_samples.npz",
    "data/processed/npy/crema_d_demo_samples.npz",
    "data/processed/hdf5/miracl_vc1_demo_samples.h5",
    "data/processed/hdf5/lrw_demo_samples.h5",
    "data/processed/hdf5/crema_d_demo_samples.h5",
    "data/processed/sqlite/demo_dataset_index.sqlite",
]

REQUIRED_ARTIFACT_FILES = [
    "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt",
    "artifacts/checkpoints/keras_h5/small_avsyncformer_compatibility.h5",
    "artifacts/databases/avsyncformer_results.sqlite",
    "artifacts/results/model_scores.csv",
    "artifacts/results/reconstruction_scores.csv",
    "artifacts/results/synchronization_scores.csv",
    "artifacts/results/temporal_scores.csv",
    "artifacts/results/ablation_scores.csv",
    "artifacts/results/cross_dataset_scores.csv",
    "artifacts/figures/architecture_overview.png",
    "artifacts/figures/preprocessing_pipeline.png",
    "artifacts/figures/generated_mouth_sequence_panel.png",
    "artifacts/figures/overall_performance_comparison.png",
    "artifacts/figures/ssim_comparison_by_dataset.png",
    "artifacts/figures/psnr_comparison_by_dataset.png",
    "artifacts/figures/synchronization_score_comparison.png",
    "artifacts/figures/audio_mouth_alignment_curve.png",
    "artifacts/figures/temporal_smoothness_comparison.png",
    "artifacts/figures/consecutive_frame_difference_curve.png",
    "artifacts/figures/ablation_visual_comparison.png",
    "artifacts/figures/ablation_metric_comparison.png",
    "artifacts/figures/cross_dataset_generalization_heatmap.png",
    "artifacts/figures/cross_dataset_qualitative_panel.png",
    "artifacts/figures/best_case_visual_panel.png",
    "artifacts/figures/failure_case_visual_panel.png",
]

CSV_COLUMN_REQUIREMENTS = {
    "model_scores.csv": {"model_name", "final_score", "reconstruction_score", "synchronization_score", "temporal_score"},
    "reconstruction_scores.csv": {"model_name", "dataset_name", "ssim", "psnr"},
    "synchronization_scores.csv": {"model_name", "sync_score", "correlation", "shifted_pair_accuracy"},
    "temporal_scores.csv": {"model_name", "temporal_score", "temporal_smoothness_error", "flicker_index", "motion_consistency_error"},
    "ablation_scores.csv": {"variant_name", "removed_component", "psnr", "ssim", "sync_score", "temporal_error", "final_score", "score_drop"},
    "cross_dataset_scores.csv": {"model_name", "train_dataset", "test_dataset", "psnr", "ssim", "synchronization_score", "temporal_score", "final_score"},
}

RESULT_DATABASE_TABLES = {"experiments", "metrics", "ablations", "cross_dataset"}
DATA_INDEX_TABLES = {"dataset_samples"}
TEXT_EXTENSIONS = {".md", ".toml", ".txt", ".yaml", ".yml", ".py"}
TEXT_FILE_NAMES = {"LICENSE", ".gitignore", "requirements.txt"}
NUMBERED_REFERENCE_PATTERN = re.compile(r"\b(?:figure|table)\s+\d+\b", re.IGNORECASE)
PRINT_PATTERN = re.compile(r"\bprint\s*\(")
COMMENT_LINE_PATTERN = re.compile(r"^\s*#")


def _assert_exists(relative_paths: list[str]) -> None:
    missing = [path for path in relative_paths if not (ROOT / path).exists()]
    if missing:
        raise AssertionError(f"Missing required paths: {missing}")


def _python_files() -> list[Path]:
    return sorted(path for path in ROOT.rglob("*.py") if ".venv" not in path.parts and "venv" not in path.parts)


def _text_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", ".venv", "venv", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_EXTENSIONS or path.name in TEXT_FILE_NAMES:
            files.append(path)
    return sorted(files)


def _validate_python_files() -> None:
    for path in _python_files():
        text = path.read_text(encoding="utf-8")
        if PRINT_PATTERN.search(text):
            raise AssertionError(f"Print statement found in Python file: {path.relative_to(ROOT).as_posix()}")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if COMMENT_LINE_PATTERN.match(line):
                raise AssertionError(f"Standalone comment line found in Python file: {path.relative_to(ROOT).as_posix()}:{line_number}")


def _validate_text_files() -> None:
    for path in _text_files():
        text = path.read_text(encoding="utf-8")
        if NUMBERED_REFERENCE_PATTERN.search(text):
            raise AssertionError(f"Numbered figure or table reference found in text file: {path.relative_to(ROOT).as_posix()}")


def _validate_configs() -> None:
    default_config = load_config(ROOT / "configs/default.yaml")
    demo_config = load_config(ROOT / "configs/demo.yaml")
    if default_config.project_name != "Small AVSyncFormer":
        raise AssertionError("configs/default.yaml project_name must be Small AVSyncFormer")
    if demo_config.project_name != "Small AVSyncFormer Demo":
        raise AssertionError("configs/demo.yaml project_name must be Small AVSyncFormer Demo")
    if demo_config.epochs != 2:
        raise AssertionError("configs/demo.yaml epochs must be 2")


def _validate_csv_outputs() -> None:
    for file_name, required_columns in CSV_COLUMN_REQUIREMENTS.items():
        frame = load_csv(ROOT / "artifacts/results" / file_name)
        if frame.empty:
            raise AssertionError(f"CSV result file is empty: artifacts/results/{file_name}")
        missing_columns = sorted(required_columns.difference(frame.columns))
        if missing_columns:
            raise AssertionError(f"CSV result file is missing columns in artifacts/results/{file_name}: {missing_columns}")


def _validate_checkpoint() -> None:
    payload = load_torch(ROOT / "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt")
    required_keys = {"model_state_dict", "config", "epoch", "metrics"}
    missing_keys = sorted(required_keys.difference(payload.keys()))
    if missing_keys:
        raise AssertionError(f"PyTorch checkpoint is missing keys: {missing_keys}")


def _validate_sqlite_database(path: Path, required_tables: set[str]) -> None:
    with sqlite3.connect(path) as connection:
        table_names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    missing_tables = sorted(required_tables.difference(table_names))
    if missing_tables:
        raise AssertionError(f"SQLite database is missing tables in {path.relative_to(ROOT).as_posix()}: {missing_tables}")


def _validate_artifact_sizes() -> None:
    for relative_path in REQUIRED_ARTIFACT_FILES:
        size = (ROOT / relative_path).stat().st_size
        if size <= 0:
            raise AssertionError(f"Artifact file is empty: {relative_path}")


def main() -> None:
    _assert_exists(REQUIRED_PROJECT_FILES)
    _assert_exists(REQUIRED_DATA_FILES)
    _assert_exists(REQUIRED_ARTIFACT_FILES)
    _validate_python_files()
    _validate_text_files()
    _validate_configs()
    _validate_csv_outputs()
    _validate_checkpoint()
    _validate_sqlite_database(ROOT / "artifacts/databases/avsyncformer_results.sqlite", RESULT_DATABASE_TABLES)
    _validate_sqlite_database(ROOT / "data/processed/sqlite/demo_dataset_index.sqlite", DATA_INDEX_TABLES)
    _validate_artifact_sizes()
    summary = {
        "project_files": len(REQUIRED_PROJECT_FILES),
        "data_files": len(REQUIRED_DATA_FILES),
        "artifact_files": len(REQUIRED_ARTIFACT_FILES),
        "validated": True,
    }
    save_json(ROOT / "artifacts/results/repository_validation.json", summary)


if __name__ == "__main__":
    main()
