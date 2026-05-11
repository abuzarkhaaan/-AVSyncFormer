from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class AVSyncFormerConfig:
    project_name: str
    seed: int
    sample_rate: int
    video_frame_rate: int
    mouth_crop_size: int
    frames_per_sample: int
    mel_bins: int
    audio_window_ms: int
    audio_hop_ms: int
    embedding_dim: int
    transformer_layers: int
    attention_heads: int
    ffn_dim: int
    dropout: float
    batch_size: int
    learning_rate: float
    epochs: int
    weight_decay: float
    negative_pairs: int
    lambda_rec: float
    lambda_ssim: float
    lambda_sync: float
    lambda_temp: float
    lambda_motion: float
    lambda_reg: float

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


def load_config(path: str | Path) -> AVSyncFormerConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return AVSyncFormerConfig(**payload)

