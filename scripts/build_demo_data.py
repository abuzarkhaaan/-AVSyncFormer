from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from avsyncformer.config import load_config
from avsyncformer.io_utils import initialize_sqlite_database, save_h5, save_npy, save_npz, write_dataframe_to_sqlite
from avsyncformer.paths import ensure_project_dirs
from avsyncformer.preprocessing import build_processed_demo_dataset


DATASET_FILE_MAP = {
    "MIRACL-VC1": "miracl_vc1",
    "LRW": "lrw",
    "CREMA-D": "crema_d",
}


def _dataset_paths(dataset_name: str) -> dict[str, Path]:
    file_token = DATASET_FILE_MAP[dataset_name]
    return {
        "npz": ROOT / "data/processed/npy" / f"{file_token}_demo_samples.npz",
        "h5": ROOT / "data/processed/hdf5" / f"{file_token}_demo_samples.h5",
        "audio_batch": ROOT / "artifacts/arrays" / f"{file_token}_log_mel_batch.npy",
        "mouth_batch": ROOT / "artifacts/arrays" / f"{file_token}_mouth_sequence_batch.npy",
    }


def main() -> None:
    ensure_project_dirs(ROOT)
    config = load_config(ROOT / "configs/demo.yaml")
    processed = build_processed_demo_dataset(config)
    sqlite_path = ROOT / "data/processed/sqlite/demo_dataset_index.sqlite"
    initialize_sqlite_database(
        sqlite_path,
        """
        DROP TABLE IF EXISTS dataset_samples;
        CREATE TABLE dataset_samples (
            sample_id TEXT PRIMARY KEY,
            dataset_name TEXT NOT NULL,
            split_name TEXT NOT NULL,
            audio_shape TEXT NOT NULL,
            reference_shape TEXT NOT NULL,
            target_shape TEXT NOT NULL,
            negative_audio_shape TEXT NOT NULL,
            npy_file TEXT NOT NULL,
            hdf5_file TEXT NOT NULL
        );
        """,
    )
    rows: list[dict[str, str]] = []
    for dataset_name, split in processed.items():
        paths = _dataset_paths(dataset_name)
        save_npz(
            paths["npz"],
            audio=split["audio"],
            reference=split["reference"],
            target=split["target"],
            negative_audio=split["negative_audio"],
            dataset_name=split["dataset_name"],
            split_name=split["split_name"],
            sample_id=split["sample_id"],
        )
        save_h5(
            paths["h5"],
            {
                "audio": {
                    "aligned_log_mel": split["audio"],
                    "negative_shifted_log_mel": split["negative_audio"],
                },
                "visual": {
                    "reference_mouth": split["reference"],
                    "target_sequence": split["target"],
                },
                "metadata": {
                    "sample_id": split["sample_id"],
                    "dataset_name": split["dataset_name"],
                },
            },
        )
        save_npy(paths["audio_batch"], split["audio"])
        save_npy(paths["mouth_batch"], split["target"])
        for index in range(int(split["audio"].shape[0])):
            rows.append(
                {
                    "sample_id": str(split["sample_id"][index]),
                    "dataset_name": str(split["dataset_name"][index]),
                    "split_name": str(split["split_name"][index]),
                    "audio_shape": "29x80",
                    "reference_shape": "96x96x3",
                    "target_shape": "29x96x96x3",
                    "negative_audio_shape": "4x29x80",
                    "npy_file": str(paths["npz"].relative_to(ROOT)).replace("\\", "/"),
                    "hdf5_file": str(paths["h5"].relative_to(ROOT)).replace("\\", "/"),
                }
            )
    write_dataframe_to_sqlite(sqlite_path, "dataset_samples", pd.DataFrame(rows), if_exists="replace")


if __name__ == "__main__":
    main()
