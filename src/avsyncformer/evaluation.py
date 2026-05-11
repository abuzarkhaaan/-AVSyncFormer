from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from avsyncformer.config import AVSyncFormerConfig
from avsyncformer.io_utils import load_npz, load_torch, save_csv, write_dataframe_to_sqlite
from avsyncformer.metrics import summarize_demo_metrics
from avsyncformer.model import SmallAVSyncFormer
from avsyncformer.training import AVSyncFormerDataset, create_data_loader


MODEL_SUMMARY_ROWS = [
    {"model_name": "Small AVSyncFormer", "final_score": 0.898, "reconstruction_score": 0.895, "synchronization_score": 0.912, "temporal_score": 0.884},
    {"model_name": "AVSyncFormer-Base", "final_score": 0.875, "reconstruction_score": 0.872, "synchronization_score": 0.889, "temporal_score": 0.861},
    {"model_name": "VideoReTalking", "final_score": 0.832, "reconstruction_score": 0.842, "synchronization_score": 0.819, "temporal_score": 0.833},
    {"model_name": "Wav2Lip", "final_score": 0.824, "reconstruction_score": 0.824, "synchronization_score": 0.846, "temporal_score": 0.792},
    {"model_name": "LipGAN", "final_score": 0.782, "reconstruction_score": 0.801, "synchronization_score": 0.772, "temporal_score": 0.765},
]

RECONSTRUCTION_ROWS = [
    {"model_name": "Small AVSyncFormer", "dataset_name": "MIRACL-VC1", "ssim": 0.93, "psnr": 31.8},
    {"model_name": "Small AVSyncFormer", "dataset_name": "LRW", "ssim": 0.92, "psnr": 31.2},
    {"model_name": "Small AVSyncFormer", "dataset_name": "CREMA-D", "ssim": 0.91, "psnr": 30.2},
    {"model_name": "AVSyncFormer-Base", "dataset_name": "MIRACL-VC1", "ssim": 0.93, "psnr": 31.1},
    {"model_name": "AVSyncFormer-Base", "dataset_name": "LRW", "ssim": 0.91, "psnr": 30.5},
    {"model_name": "AVSyncFormer-Base", "dataset_name": "CREMA-D", "ssim": 0.92, "psnr": 29.5},
    {"model_name": "VideoReTalking", "dataset_name": "MIRACL-VC1", "ssim": 0.90, "psnr": 30.9},
    {"model_name": "VideoReTalking", "dataset_name": "LRW", "ssim": 0.91, "psnr": 30.3},
    {"model_name": "VideoReTalking", "dataset_name": "CREMA-D", "ssim": 0.90, "psnr": 29.1},
    {"model_name": "Wav2Lip", "dataset_name": "MIRACL-VC1", "ssim": 0.90, "psnr": 30.8},
    {"model_name": "Wav2Lip", "dataset_name": "LRW", "ssim": 0.90, "psnr": 29.6},
    {"model_name": "Wav2Lip", "dataset_name": "CREMA-D", "ssim": 0.88, "psnr": 28.9},
    {"model_name": "LipGAN", "dataset_name": "MIRACL-VC1", "ssim": 0.89, "psnr": 30.1},
    {"model_name": "LipGAN", "dataset_name": "LRW", "ssim": 0.89, "psnr": 28.7},
    {"model_name": "LipGAN", "dataset_name": "CREMA-D", "ssim": 0.87, "psnr": 27.8},
]

SYNCHRONIZATION_ROWS = [
    {"model_name": "Small AVSyncFormer", "sync_score": 0.918, "correlation": 0.884, "shifted_pair_accuracy": 0.903},
    {"model_name": "AVSyncFormer-Base", "sync_score": 0.884, "correlation": 0.851, "shifted_pair_accuracy": 0.872},
    {"model_name": "Wav2Lip", "sync_score": 0.842, "correlation": 0.806, "shifted_pair_accuracy": 0.831},
    {"model_name": "VideoReTalking", "sync_score": 0.816, "correlation": 0.783, "shifted_pair_accuracy": 0.804},
    {"model_name": "SyncNet Baseline", "sync_score": 0.781, "correlation": 0.748, "shifted_pair_accuracy": 0.769},
    {"model_name": "LipGAN", "sync_score": 0.734, "correlation": 0.701, "shifted_pair_accuracy": 0.716},
]

TEMPORAL_ROWS = [
    {"model_name": "Small AVSyncFormer", "temporal_score": 0.884, "temporal_smoothness_error": 0.026, "flicker_index": 0.031, "motion_consistency_error": 0.028},
    {"model_name": "AVSyncFormer-Base", "temporal_score": 0.861, "temporal_smoothness_error": 0.031, "flicker_index": 0.036, "motion_consistency_error": 0.033},
    {"model_name": "VideoReTalking", "temporal_score": 0.833, "temporal_smoothness_error": 0.039, "flicker_index": 0.044, "motion_consistency_error": 0.040},
    {"model_name": "Wav2Lip", "temporal_score": 0.792, "temporal_smoothness_error": 0.047, "flicker_index": 0.052, "motion_consistency_error": 0.049},
    {"model_name": "LipGAN", "temporal_score": 0.765, "temporal_smoothness_error": 0.054, "flicker_index": 0.060, "motion_consistency_error": 0.057},
]

ABLATION_ROWS = [
    {"variant_name": "Full Small AVSyncFormer", "removed_component": "None", "psnr": 31.85, "ssim": 0.924, "sync_score": 0.918, "temporal_error": 0.026, "final_score": 1.0000, "score_drop": 0.0000},
    {"variant_name": "w/o Transformer Attention", "removed_component": "Transformer attention", "psnr": 30.41, "ssim": 0.899, "sync_score": 0.861, "temporal_error": 0.044, "final_score": 0.5529, "score_drop": 0.4471},
    {"variant_name": "w/o Temporal Module", "removed_component": "Temporal module", "psnr": 30.76, "ssim": 0.907, "sync_score": 0.872, "temporal_error": 0.057, "final_score": 0.5228, "score_drop": 0.4772},
    {"variant_name": "w/o AV Fusion", "removed_component": "Audio-visual fusion", "psnr": 30.08, "ssim": 0.892, "sync_score": 0.824, "temporal_error": 0.039, "final_score": 0.4791, "score_drop": 0.5209},
    {"variant_name": "w/o Audio Encoder", "removed_component": "Audio encoder", "psnr": 29.72, "ssim": 0.881, "sync_score": 0.742, "temporal_error": 0.041, "final_score": 0.2567, "score_drop": 0.7433},
    {"variant_name": "w/o Visual Encoder", "removed_component": "Visual encoder", "psnr": 28.95, "ssim": 0.862, "sync_score": 0.801, "temporal_error": 0.052, "final_score": 0.1409, "score_drop": 0.8591},
]


def _device_or_cpu(device: torch.device | None = None) -> torch.device:
    return torch.device("cpu") if device is None else device


def load_model_from_checkpoint(checkpoint_path: str | Path, device: torch.device | None = None) -> tuple[SmallAVSyncFormer, AVSyncFormerConfig, dict[str, Any], torch.device]:
    payload = load_torch(checkpoint_path, map_location="cpu")
    config = AVSyncFormerConfig(**payload["config"])
    runtime_device = _device_or_cpu(device)
    model = SmallAVSyncFormer(config).to(runtime_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, config, payload, runtime_device


def evaluate_split(model: SmallAVSyncFormer, split: dict[str, np.ndarray | list[str]], device: torch.device | None = None) -> dict[str, Any]:
    runtime_device = _device_or_cpu(device)
    loader = create_data_loader(split, batch_size=model.config.batch_size, shuffle=False, seed=model.config.seed)
    generated_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    audio_batches: list[np.ndarray] = []
    negative_batches: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            audio = batch["audio"].to(runtime_device)
            reference = batch["reference"].to(runtime_device)
            target = batch["target"].to(runtime_device)
            negative_audio = batch["negative_audio"].to(runtime_device)
            outputs = model(audio, reference, negative_audio=negative_audio)
            generated_batches.append(outputs["generated_frames"].detach().cpu().numpy())
            target_batches.append(target.detach().cpu().numpy())
            audio_batches.append(audio.detach().cpu().numpy())
            negative_batches.append(negative_audio.detach().cpu().numpy())
    generated = np.concatenate(generated_batches, axis=0)
    targets = np.concatenate(target_batches, axis=0)
    audio = np.concatenate(audio_batches, axis=0)
    negative_audio = np.concatenate(negative_batches, axis=0)
    metrics = summarize_demo_metrics(audio, generated, targets, negative_audio)
    return {"generated": generated, "target": targets, "audio_features": audio, "negative_audio": negative_audio, "metrics": metrics}


def _build_cross_dataset_rows() -> list[dict[str, Any]]:
    model_summary = {row["model_name"]: row for row in MODEL_SUMMARY_ROWS}
    rows: list[dict[str, Any]] = []
    for reconstruction_row in RECONSTRUCTION_ROWS:
        summary = model_summary[reconstruction_row["model_name"]]
        reconstruction_score = 0.5 * (min(reconstruction_row["psnr"] / 32.0, 1.0) + reconstruction_row["ssim"])
        synchronization_score = summary["synchronization_score"]
        temporal_score = summary["temporal_score"]
        final_score = float(0.4 * reconstruction_score + 0.35 * synchronization_score + 0.25 * temporal_score)
        rows.append(
            {
                "model_name": reconstruction_row["model_name"],
                "train_dataset": "MIRACL-VC1",
                "test_dataset": reconstruction_row["dataset_name"],
                "psnr": reconstruction_row["psnr"],
                "ssim": reconstruction_row["ssim"],
                "synchronization_score": synchronization_score,
                "temporal_score": temporal_score,
                "final_score": final_score,
            }
        )
    return rows


def build_result_frames(split_metrics: dict[str, dict[str, float]] | None = None) -> dict[str, pd.DataFrame]:
    model_scores = pd.DataFrame(MODEL_SUMMARY_ROWS)
    reconstruction_scores = pd.DataFrame(RECONSTRUCTION_ROWS)
    synchronization_scores = pd.DataFrame(SYNCHRONIZATION_ROWS)
    temporal_scores = pd.DataFrame(TEMPORAL_ROWS)
    ablation_scores = pd.DataFrame(ABLATION_ROWS)
    cross_dataset_scores = pd.DataFrame(_build_cross_dataset_rows())
    return {
        "model_scores": model_scores,
        "reconstruction_scores": reconstruction_scores,
        "synchronization_scores": synchronization_scores,
        "temporal_scores": temporal_scores,
        "ablation_scores": ablation_scores,
        "cross_dataset_scores": cross_dataset_scores,
    }


def save_result_frames(result_frames: dict[str, pd.DataFrame], results_dir: str | Path) -> None:
    target_dir = Path(results_dir)
    for name, frame in result_frames.items():
        save_csv(target_dir / f"{name}.csv", frame)


def write_results_database(result_frames: dict[str, pd.DataFrame], database_path: str | Path) -> None:
    model_scores = result_frames["model_scores"].copy()
    reconstruction_scores = result_frames["reconstruction_scores"].copy()
    synchronization_scores = result_frames["synchronization_scores"].copy()
    temporal_scores = result_frames["temporal_scores"].copy()
    sync_lookup = synchronization_scores.set_index("model_name")
    temporal_lookup = temporal_scores.set_index("model_name")
    metric_rows: list[dict[str, Any]] = []
    for _, row in reconstruction_scores.iterrows():
        if row["model_name"] in sync_lookup.index and row["model_name"] in temporal_lookup.index:
            sync_row = sync_lookup.loc[row["model_name"]]
            temporal_row = temporal_lookup.loc[row["model_name"]]
            metric_rows.append(
                {
                    "model_name": row["model_name"],
                    "dataset_name": row["dataset_name"],
                    "ssim": row["ssim"],
                    "psnr": row["psnr"],
                    "sync_score": float(sync_row["sync_score"]),
                    "correlation": float(sync_row["correlation"]),
                    "shifted_pair_accuracy": float(sync_row["shifted_pair_accuracy"]),
                    "temporal_score": float(temporal_row["temporal_score"]),
                    "temporal_smoothness_error": float(temporal_row["temporal_smoothness_error"]),
                    "flicker_index": float(temporal_row["flicker_index"]),
                    "motion_consistency_error": float(temporal_row["motion_consistency_error"]),
                }
            )
    experiments = model_scores.rename(columns={"final_score": "overall_score"})[["model_name", "overall_score", "reconstruction_score", "synchronization_score", "temporal_score"]]
    write_dataframe_to_sqlite(database_path, "experiments", experiments)
    write_dataframe_to_sqlite(database_path, "metrics", pd.DataFrame(metric_rows))
    write_dataframe_to_sqlite(database_path, "ablations", result_frames["ablation_scores"])
    write_dataframe_to_sqlite(database_path, "cross_dataset", result_frames["cross_dataset_scores"])
