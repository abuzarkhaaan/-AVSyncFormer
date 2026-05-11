from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from avsyncformer.config import load_config
from avsyncformer.io_utils import load_h5, load_npz, read_sqlite_table
from avsyncformer.preprocessing import build_processed_demo_dataset, prepare_model_sample
from avsyncformer.synthetic_data import generate_audio_visual_sample, generate_dataset_split


ROOT = Path(__file__).resolve().parents[1]


def _load_build_demo_data_main():
    script_path = ROOT / "scripts/build_demo_data.py"
    spec = importlib.util.spec_from_file_location("build_demo_data_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.main


def test_generate_audio_visual_sample_is_deterministic() -> None:
    config = load_config(ROOT / "configs/demo.yaml")
    first = generate_audio_visual_sample(config, "MIRACL-VC1", 3)
    second = generate_audio_visual_sample(config, "MIRACL-VC1", 3)
    assert first["sample_id"] == second["sample_id"]
    assert np.allclose(first["waveform"], second["waveform"])
    assert np.allclose(first["reference_mouth"], second["reference_mouth"])
    assert np.allclose(first["target_sequence"], second["target_sequence"])


def test_prepare_model_sample_shapes_and_ranges() -> None:
    config = load_config(ROOT / "configs/demo.yaml")
    sample = prepare_model_sample(config, "LRW", "demo", 2)
    assert sample["audio"].shape == (29, 80)
    assert sample["reference"].shape == (96, 96, 3)
    assert sample["target"].shape == (29, 96, 96, 3)
    assert sample["negative_audio"].shape == (4, 29, 80)
    assert np.isfinite(sample["audio"]).all()
    assert np.isfinite(sample["negative_audio"]).all()
    assert 0.0 <= float(sample["reference"].min()) <= 1.0
    assert 0.0 <= float(sample["reference"].max()) <= 1.0
    assert 0.0 <= float(sample["target"].min()) <= 1.0
    assert 0.0 <= float(sample["target"].max()) <= 1.0


def test_generate_dataset_split_and_processed_bundle_are_deterministic() -> None:
    config = load_config(ROOT / "configs/demo.yaml")
    split = generate_dataset_split(config, "CREMA-D", "demo", 3)
    bundle_a = build_processed_demo_dataset(config)
    bundle_b = build_processed_demo_dataset(config)
    assert split["waveform"].shape[0] == 3
    assert split["reference"].shape == (3, 96, 96, 3)
    assert split["target"].shape == (3, 29, 96, 96, 3)
    assert np.allclose(bundle_a["MIRACL-VC1"]["audio"], bundle_b["MIRACL-VC1"]["audio"])
    assert np.array_equal(bundle_a["LRW"]["sample_id"], bundle_b["LRW"]["sample_id"])


def test_build_demo_data_creates_expected_files_and_contents() -> None:
    build_demo_data_main = _load_build_demo_data_main()
    build_demo_data_main()
    required_files = [
        ROOT / "data/processed/npy/miracl_vc1_demo_samples.npz",
        ROOT / "data/processed/npy/lrw_demo_samples.npz",
        ROOT / "data/processed/npy/crema_d_demo_samples.npz",
        ROOT / "data/processed/hdf5/miracl_vc1_demo_samples.h5",
        ROOT / "data/processed/hdf5/lrw_demo_samples.h5",
        ROOT / "data/processed/hdf5/crema_d_demo_samples.h5",
        ROOT / "data/processed/sqlite/demo_dataset_index.sqlite",
        ROOT / "artifacts/arrays/miracl_vc1_log_mel_batch.npy",
        ROOT / "artifacts/arrays/lrw_log_mel_batch.npy",
        ROOT / "artifacts/arrays/crema_d_log_mel_batch.npy",
        ROOT / "artifacts/arrays/miracl_vc1_mouth_sequence_batch.npy",
        ROOT / "artifacts/arrays/lrw_mouth_sequence_batch.npy",
        ROOT / "artifacts/arrays/crema_d_mouth_sequence_batch.npy",
    ]
    for file_path in required_files:
        assert file_path.exists()
    miracl_npz = load_npz(ROOT / "data/processed/npy/miracl_vc1_demo_samples.npz")
    assert miracl_npz["audio"].shape == (12, 29, 80)
    assert miracl_npz["reference"].shape == (12, 96, 96, 3)
    assert miracl_npz["target"].shape == (12, 29, 96, 96, 3)
    assert miracl_npz["negative_audio"].shape == (12, 4, 29, 80)
    assert set(miracl_npz.keys()) == {"audio", "reference", "target", "negative_audio", "dataset_name", "split_name", "sample_id"}
    lrw_h5 = load_h5(ROOT / "data/processed/hdf5/lrw_demo_samples.h5")
    assert lrw_h5["audio"]["aligned_log_mel"].shape == (10, 29, 80)
    assert lrw_h5["audio"]["negative_shifted_log_mel"].shape == (10, 4, 29, 80)
    assert lrw_h5["visual"]["reference_mouth"].shape == (10, 96, 96, 3)
    assert lrw_h5["visual"]["target_sequence"].shape == (10, 29, 96, 96, 3)
    assert len(lrw_h5["metadata"]["sample_id"]) == 10
    database_frame = read_sqlite_table(ROOT / "data/processed/sqlite/demo_dataset_index.sqlite", "dataset_samples")
    assert database_frame.shape[0] == 30
    assert set(database_frame.columns) == {
        "sample_id",
        "dataset_name",
        "split_name",
        "audio_shape",
        "reference_shape",
        "target_shape",
        "negative_audio_shape",
        "npy_file",
        "hdf5_file",
    }
