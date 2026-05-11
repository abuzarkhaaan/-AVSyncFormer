from pathlib import Path

from avsyncformer.config import AVSyncFormerConfig, load_config


def test_load_default_config() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
    assert isinstance(config, AVSyncFormerConfig)
    assert config.project_name == "Small AVSyncFormer"
    assert config.frames_per_sample == 29
    assert config.mel_bins == 80
    assert config.epochs == 100


def test_load_demo_config() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs/demo.yaml")
    assert config.project_name == "Small AVSyncFormer Demo"
    assert config.batch_size == 2
    assert config.epochs == 2

