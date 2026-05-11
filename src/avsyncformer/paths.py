from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_PROJECT_DIRECTORIES = [
    "small_avsyncformer",
    "src",
    "src/avsyncformer",
    "scripts",
    "data",
    "data/raw",
    "data/raw/MIRACL_VC1",
    "data/raw/LRW",
    "data/raw/CREMA_D",
    "data/processed",
    "data/processed/npy",
    "data/processed/hdf5",
    "data/processed/sqlite",
    "artifacts",
    "artifacts/checkpoints",
    "artifacts/checkpoints/pytorch",
    "artifacts/checkpoints/keras_h5",
    "artifacts/arrays",
    "artifacts/databases",
    "artifacts/results",
    "artifacts/figures",
    "artifacts/logs",
    "artifacts/hdf5",
    "configs",
    "notebooks",
    "tests",
    "docs",
]


def ensure_project_dirs(base_dir: str | Path | None = None) -> dict[str, Path]:
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    created: dict[str, Path] = {}
    for relative_path in REQUIRED_PROJECT_DIRECTORIES:
        directory = root / relative_path
        directory.mkdir(parents=True, exist_ok=True)
        created[relative_path] = directory
    return created

