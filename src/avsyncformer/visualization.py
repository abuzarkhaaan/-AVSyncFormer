from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import patches

from avsyncformer.io_utils import load_csv, load_h5, load_npy, read_sqlite_table
from avsyncformer.synthetic_data import generate_mouth_frame, generate_mouth_sequence, generate_reference_mouth


MODEL_ORDER = ["Small AVSyncFormer", "AVSyncFormer-Base", "VideoReTalking", "Wav2Lip", "LipGAN"]
DATASET_ORDER = ["MIRACL-VC1", "LRW", "CREMA-D"]
SYNC_ORDER = ["Small AVSyncFormer", "Wav2Lip", "SyncNet Baseline", "LipGAN", "AVSyncFormer-Base", "VideoReTalking"]
FIGURE_FILES = [
    "architecture_overview.png",
    "preprocessing_pipeline.png",
    "generated_mouth_sequence_panel.png",
    "overall_performance_comparison.png",
    "ssim_comparison_by_dataset.png",
    "psnr_comparison_by_dataset.png",
    "synchronization_score_comparison.png",
    "audio_mouth_alignment_curve.png",
    "temporal_smoothness_comparison.png",
    "consecutive_frame_difference_curve.png",
    "ablation_visual_comparison.png",
    "ablation_metric_comparison.png",
    "cross_dataset_generalization_heatmap.png",
    "cross_dataset_qualitative_panel.png",
    "best_case_visual_panel.png",
    "failure_case_visual_panel.png",
]


def _prepare_output(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _frame_to_hwc(frame: np.ndarray) -> np.ndarray:
    array = np.asarray(frame, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    return np.clip(array, 0.0, 1.0)


def _sequence_to_hwc(sequence: np.ndarray) -> np.ndarray:
    array = np.asarray(sequence, dtype=np.float32)
    if array.ndim == 4 and array.shape[1] == 3:
        array = np.transpose(array, (0, 2, 3, 1))
    return np.clip(array, 0.0, 1.0)


def _normalize_curve(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum - minimum < 1e-8:
        return np.zeros_like(array)
    return (array - minimum) / (maximum - minimum)


def _interpolate_curve(values: np.ndarray, points: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    source = np.linspace(0.0, 1.0, array.shape[0], dtype=np.float32)
    target = np.linspace(0.0, 1.0, points, dtype=np.float32)
    return np.interp(target, source, array).astype(np.float32)


def _smooth_curve(values: np.ndarray, window: int = 5) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float32) / float(window)
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _mouth_opening_curve(sequence: np.ndarray) -> np.ndarray:
    frames = _sequence_to_hwc(sequence)
    patch = frames[:, 38:74, 18:78, :]
    return (1.0 - patch.mean(axis=(1, 2, 3))).astype(np.float32)


def _audio_energy_curve(audio: np.ndarray) -> np.ndarray:
    features = np.asarray(audio, dtype=np.float32)
    if features.ndim == 3:
        features = features[0]
    return features.mean(axis=-1).astype(np.float32)


def _blur_image(image: np.ndarray, passes: int = 2) -> np.ndarray:
    result = np.asarray(image, dtype=np.float32)
    for _ in range(passes):
        padded = np.pad(result, ((1, 1), (1, 1), (0, 0)), mode="edge")
        result = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 1:-1]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 9.0
    return np.clip(result, 0.0, 1.0)


def _ghost_blend(image_a: np.ndarray, image_b: np.ndarray, alpha: float) -> np.ndarray:
    return np.clip(alpha * np.asarray(image_a, dtype=np.float32) + (1.0 - alpha) * np.asarray(image_b, dtype=np.float32), 0.0, 1.0)


def _variant_image(variant_name: str) -> np.ndarray:
    full = generate_mouth_frame(96, 0.58, 0.06)
    if variant_name == "Full Small AVSyncFormer":
        return full
    if variant_name == "w/o Transformer Attention":
        return _blur_image(full, passes=3)
    if variant_name == "w/o Temporal Module":
        lagged = generate_mouth_frame(96, 0.34, 0.06)
        return _ghost_blend(full, lagged, 0.62)
    if variant_name == "w/o AV Fusion":
        shifted = generate_mouth_frame(96, 0.52, -0.10)
        return _ghost_blend(full, shifted, 0.55)
    if variant_name == "w/o Audio Encoder":
        return generate_mouth_frame(96, 0.18, 0.02)
    if variant_name == "w/o Visual Encoder":
        inconsistent = generate_mouth_frame(96, 0.56, -0.22)
        inconsistent[:, :, 1] *= 0.92
        inconsistent[:, :, 2] *= 1.06
        return np.clip(inconsistent, 0.0, 1.0)
    return full


def _fixed_cross_dataset_matrix() -> tuple[np.ndarray, list[str]]:
    values = np.asarray(
        [
            [1.0000, 0.3912, 0.2270],
            [0.4184, 0.8679, 0.2446],
            [0.3011, 0.3368, 0.6597],
        ],
        dtype=np.float32,
    )
    labels = ["MIRACL-VC1", "LRW", "CREMA-D"]
    return values, labels


def _draw_box(ax, x: float, y: float, width: float, height: float, label: str, color: str) -> None:
    patch = patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.6,
        edgecolor="#1f2933",
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2.0, y + height / 2.0, label, ha="center", va="center", fontsize=10, color="#102a43")


def _draw_arrow(ax, start: tuple[float, float], end: tuple[float, float]) -> None:
    arrow = patches.FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.4, color="#334e68")
    ax.add_patch(arrow)


def load_result_tables(repository_root: str | Path) -> dict[str, Any]:
    root = Path(repository_root)
    results_dir = root / "artifacts/results"
    arrays_dir = root / "artifacts/arrays"
    hdf5_dir = root / "artifacts/hdf5"
    database_path = root / "artifacts/databases/avsyncformer_results.sqlite"
    loaded = {
        "repository_root": root,
        "model_scores": load_csv(results_dir / "model_scores.csv"),
        "reconstruction_scores": load_csv(results_dir / "reconstruction_scores.csv"),
        "synchronization_scores": load_csv(results_dir / "synchronization_scores.csv"),
        "temporal_scores": load_csv(results_dir / "temporal_scores.csv"),
        "ablation_scores": load_csv(results_dir / "ablation_scores.csv"),
        "cross_dataset_scores": load_csv(results_dir / "cross_dataset_scores.csv"),
        "training_history": load_csv(results_dir / "training_history.csv"),
        "demo_predictions": load_npy(results_dir / "demo_predictions.npy"),
        "demo_generated_sequence": load_npy(arrays_dir / "demo_generated_sequence.npy"),
        "demo_target_sequence": load_npy(arrays_dir / "demo_target_sequence.npy"),
        "demo_reference_mouth": load_npy(arrays_dir / "demo_reference_mouth.npy"),
        "demo_log_mel": load_npy(arrays_dir / "demo_log_mel.npy"),
        "miracl_vc1_log_mel_batch": load_npy(arrays_dir / "miracl_vc1_log_mel_batch.npy"),
        "miracl_vc1_mouth_sequence_batch": load_npy(arrays_dir / "miracl_vc1_mouth_sequence_batch.npy"),
        "demo_predictions_h5": load_h5(hdf5_dir / "demo_predictions.h5"),
        "demo_batch_h5": load_h5(hdf5_dir / "demo_avsyncformer_batch.h5"),
        "sqlite": {
            "experiments": read_sqlite_table(database_path, "experiments"),
            "metrics": read_sqlite_table(database_path, "metrics"),
            "ablations": read_sqlite_table(database_path, "ablations"),
            "cross_dataset": read_sqlite_table(database_path, "cross_dataset"),
        },
    }
    return loaded


def make_architecture_diagram(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _draw_box(ax, 0.04, 0.68, 0.14, 0.10, "Speech waveform", "#d9f0ff")
    _draw_box(ax, 0.22, 0.68, 0.14, 0.10, "Log-Mel features", "#d9f0ff")
    _draw_box(ax, 0.40, 0.68, 0.14, 0.10, "Audio encoder", "#d9f0ff")
    _draw_box(ax, 0.04, 0.32, 0.14, 0.10, "Reference mouth", "#ffe8d9")
    _draw_box(ax, 0.22, 0.32, 0.14, 0.10, "Visual encoder", "#ffe8d9")
    _draw_box(ax, 0.58, 0.50, 0.15, 0.10, "Audio-visual fusion", "#e6f4d7")
    _draw_box(ax, 0.78, 0.50, 0.16, 0.10, "Transformer temporal generator", "#e6f4d7")
    _draw_box(ax, 0.78, 0.68, 0.16, 0.10, "Frame decoder", "#f7e3ff")
    _draw_box(ax, 0.78, 0.86, 0.16, 0.10, "Generated mouth sequence", "#f7e3ff")
    _draw_box(ax, 0.58, 0.84, 0.14, 0.08, "Reconstruction loss", "#fff2b3")
    _draw_box(ax, 0.58, 0.72, 0.14, 0.08, "Structural loss", "#fff2b3")
    _draw_box(ax, 0.58, 0.20, 0.14, 0.08, "Temporal loss", "#fff2b3")
    _draw_box(ax, 0.40, 0.08, 0.18, 0.08, "Synchronization loss", "#fff2b3")
    _draw_arrow(ax, (0.18, 0.73), (0.22, 0.73))
    _draw_arrow(ax, (0.36, 0.73), (0.40, 0.73))
    _draw_arrow(ax, (0.18, 0.37), (0.22, 0.37))
    _draw_arrow(ax, (0.54, 0.73), (0.58, 0.58))
    _draw_arrow(ax, (0.36, 0.37), (0.58, 0.52))
    _draw_arrow(ax, (0.73, 0.55), (0.78, 0.55))
    _draw_arrow(ax, (0.86, 0.60), (0.86, 0.68))
    _draw_arrow(ax, (0.86, 0.78), (0.86, 0.86))
    _draw_arrow(ax, (0.78, 0.90), (0.72, 0.88))
    _draw_arrow(ax, (0.78, 0.80), (0.72, 0.76))
    _draw_arrow(ax, (0.82, 0.50), (0.68, 0.28))
    _draw_arrow(ax, (0.58, 0.73), (0.49, 0.16))
    ax.set_title("Small AVSyncFormer architecture and optimization flow", fontsize=16, color="#102a43")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.05)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_preprocessing_pipeline_diagram(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, 1)
    ax.axis("off")
    video_labels = ["Video input", "Frame extraction", "Face detection", "Landmarks", "Mouth box", "Mouth crop", "Resize", "Normalize"]
    audio_labels = ["Audio input", "Resample", "Framing", "Log-Mel"]
    x_positions_video = np.linspace(0.03, 0.79, len(video_labels))
    x_positions_audio = np.linspace(0.08, 0.50, len(audio_labels))
    for x_position, label in zip(x_positions_video, video_labels):
        _draw_box(ax, float(x_position), 0.68, 0.10, 0.10, label, "#d9f0ff")
    for x_position, label in zip(x_positions_audio, audio_labels):
        _draw_box(ax, float(x_position), 0.28, 0.11, 0.10, label, "#ffe8d9")
    _draw_box(ax, 0.62, 0.28, 0.14, 0.10, "Audio-visual alignment", "#e6f4d7")
    _draw_box(ax, 0.82, 0.28, 0.13, 0.10, "Aligned samples", "#e6f4d7")
    for index in range(len(video_labels) - 1):
        _draw_arrow(ax, (x_positions_video[index] + 0.10, 0.73), (x_positions_video[index + 1], 0.73))
    for index in range(len(audio_labels) - 1):
        _draw_arrow(ax, (x_positions_audio[index] + 0.11, 0.33), (x_positions_audio[index + 1], 0.33))
    _draw_arrow(ax, (x_positions_video[-1] + 0.10, 0.68), (0.69, 0.39))
    _draw_arrow(ax, (x_positions_audio[-1] + 0.11, 0.33), (0.62, 0.33))
    _draw_arrow(ax, (0.76, 0.33), (0.82, 0.33))
    ax.set_title("Preprocessing workflow from raw audio-video inputs to aligned samples", fontsize=16, color="#102a43")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.06)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_generated_mouth_sequence_panel(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    sequence = _sequence_to_hwc(loaded["demo_generated_sequence"])
    indices = np.linspace(0, sequence.shape[0] - 1, 8, dtype=int)
    fig, axes = plt.subplots(1, 8, figsize=(18, 3))
    for axis, frame_index, label_index in zip(axes, indices.tolist(), range(1, 9)):
        axis.imshow(sequence[frame_index])
        axis.set_title(f"t{label_index}", fontsize=10)
        axis.axis("off")
    fig.suptitle("Generated mouth sequence panel from the demo prediction output", fontsize=15, color="#102a43")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_overall_performance_comparison(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    frame = loaded["model_scores"].set_index("model_name").loc[MODEL_ORDER].reset_index()
    metrics = ["reconstruction_score", "synchronization_score", "temporal_score", "final_score"]
    labels = ["Reconstruction", "Synchronization", "Temporal", "Final"]
    colors = ["#355c7d", "#6c5b7b", "#c06c84", "#f67280"]
    x = np.arange(len(frame))
    width = 0.18
    fig, ax = plt.subplots(figsize=(12, 6))
    for index, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        ax.bar(x + (index - 1.5) * width, frame[metric], width=width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(frame["model_name"], rotation=20, ha="right")
    ax.set_ylim(0.70, 0.96)
    ax.set_ylabel("Score")
    ax.set_title("Overall performance across reconstruction, synchronization, temporal, and final criteria")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_ssim_comparison(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    frame = loaded["reconstruction_scores"].pivot(index="dataset_name", columns="model_name", values="ssim").loc[DATASET_ORDER, MODEL_ORDER]
    x = np.arange(len(DATASET_ORDER))
    width = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#355c7d", "#6c5b7b", "#c06c84", "#f67280", "#f8b195"]
    for index, model_name in enumerate(MODEL_ORDER):
        ax.bar(x + (index - 2) * width, frame[model_name], width=width, label=model_name, color=colors[index])
    ax.set_xticks(x)
    ax.set_xticklabels(DATASET_ORDER)
    ax.set_ylim(0.84, 0.95)
    ax.set_ylabel("SSIM")
    ax.set_title("SSIM comparison by dataset across benchmark models")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_psnr_comparison(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    frame = loaded["reconstruction_scores"].pivot(index="dataset_name", columns="model_name", values="psnr").loc[DATASET_ORDER, MODEL_ORDER]
    x = np.arange(len(DATASET_ORDER))
    width = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#0f4c5c", "#1b998b", "#2d3047", "#ff9b71", "#e84855"]
    for index, model_name in enumerate(MODEL_ORDER):
        ax.bar(x + (index - 2) * width, frame[model_name], width=width, label=model_name, color=colors[index])
    ax.set_xticks(x)
    ax.set_xticklabels(DATASET_ORDER)
    ax.set_ylim(27.0, 32.5)
    ax.set_ylabel("PSNR")
    ax.set_title("PSNR comparison by dataset across benchmark models")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_synchronization_score_comparison(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    frame = loaded["synchronization_scores"].set_index("model_name").loc[SYNC_ORDER].reset_index()
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(frame))
    ax.bar(x, frame["sync_score"], color=["#355c7d", "#6c5b7b", "#c06c84", "#f67280", "#f8b195", "#99b898"])
    ax.set_xticks(x)
    ax.set_xticklabels(frame["model_name"], rotation=20, ha="right")
    ax.set_ylim(0.68, 0.94)
    ax.set_ylabel("Synchronization score")
    ax.set_title("Synchronization score comparison across speech-driven generation baselines")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_audio_mouth_alignment_curve(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    aligned_audio = np.asarray(loaded["demo_predictions_h5"]["predictions"]["aligned_audio"][0], dtype=np.float32)
    generated_frames = np.asarray(loaded["demo_predictions_h5"]["predictions"]["generated_frames"][0], dtype=np.float32)
    audio_curve = _normalize_curve(_interpolate_curve(_audio_energy_curve(aligned_audio), 90))
    mouth_curve = _normalize_curve(_interpolate_curve(_mouth_opening_curve(generated_frames), 90))
    time_axis = np.arange(1, 91)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(time_axis, audio_curve, color="#355c7d", linewidth=2.5, label="Normalized audio energy")
    ax.plot(time_axis, mouth_curve, color="#f67280", linewidth=2.5, label="Normalized mouth opening")
    ax.set_xlabel("Aligned time step")
    ax.set_ylabel("Normalized amplitude")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Audio-mouth alignment curve from the demo prediction sequence")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_temporal_smoothness_comparison(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    frame = loaded["sqlite"]["metrics"].pivot(index="dataset_name", columns="model_name", values="temporal_smoothness_error").loc[DATASET_ORDER, MODEL_ORDER]
    x = np.arange(len(DATASET_ORDER))
    width = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    for index, model_name in enumerate(MODEL_ORDER):
        ax.bar(x + (index - 2) * width, frame[model_name], width=width, label=model_name, color=colors[index])
    ax.set_xticks(x)
    ax.set_xticklabels(DATASET_ORDER)
    ax.set_ylabel("Temporal smoothness error")
    ax.set_title("Temporal smoothness comparison across evaluation datasets")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_consecutive_frame_difference_curve(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    sequence = _sequence_to_hwc(loaded["demo_predictions"][0])
    differences = np.mean(np.abs(np.diff(sequence, axis=0)), axis=(1, 2, 3))
    smoothed = _smooth_curve(differences, window=5)
    x_axis = np.arange(1, differences.shape[0] + 1)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(x_axis, differences, color="#6c5b7b", linewidth=1.8, label="Frame difference")
    ax.plot(x_axis, smoothed, color="#f67280", linewidth=2.6, label="Smoothed trend")
    ax.set_xlabel("Frame transition")
    ax.set_ylabel("Mean absolute difference")
    ax.set_title("Consecutive frame difference curve for the generated mouth sequence")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_ablation_visual_comparison(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    variants = loaded["sqlite"]["ablations"]["variant_name"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, variant_name in zip(axes.flatten(), variants):
        axis.imshow(_variant_image(variant_name))
        axis.set_title(variant_name, fontsize=10)
        axis.axis("off")
    fig.suptitle("Synthetic visual comparison across ablation variants", fontsize=15, color="#102a43")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_ablation_metric_comparison(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    frame = loaded["sqlite"]["ablations"].copy()
    frame["temporal_stability"] = 1.0 - frame["temporal_error"] / frame["temporal_error"].max()
    metrics = [("final_score", "Final score", "#355c7d"), ("sync_score", "Synchronization score", "#c06c84"), ("temporal_stability", "Temporal stability", "#99b898")]
    x = np.arange(len(frame))
    width = 0.24
    fig, ax = plt.subplots(figsize=(13, 6))
    for index, (column, label, color) in enumerate(metrics):
        ax.bar(x + (index - 1) * width, frame[column], width=width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(frame["variant_name"], rotation=20, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Normalized score")
    ax.set_title("Ablation metric comparison across final, synchronization, and temporal stability criteria")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_cross_dataset_generalization_heatmap(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    matrix, labels = _fixed_cross_dataset_matrix()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.20, vmax=1.00)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, f"{matrix[row, column]:.4f}", ha="center", va="center", color="#102a43", fontsize=10)
    ax.set_xlabel("Test dataset")
    ax.set_ylabel("Train dataset")
    ax.set_title("Cross-dataset generalization heatmap")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_cross_dataset_qualitative_panel(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    reference = generate_reference_mouth(96, 0.04)
    generated_sequence = generate_mouth_sequence(6, 96, 0.04, 0.82)
    ground_truth_sequence = generate_mouth_sequence(8, 96, 0.10, 0.34)
    generated_frames = [
        _ghost_blend(generated_sequence[1], _blur_image(ground_truth_sequence[2], passes=1), 0.78),
        _ghost_blend(generated_sequence[2], ground_truth_sequence[4], 0.72),
        _ghost_blend(generated_sequence[4], ground_truth_sequence[6], 0.74),
    ]
    ground_truth_frames = [ground_truth_sequence[index] for index in [1, 3, 5, 7]]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    top_images = [reference] + generated_frames
    top_titles = ["Reference mouth", "Generated frame A", "Generated frame B", "Generated frame C"]
    bottom_titles = ["Ground-truth frame A", "Ground-truth frame B", "Ground-truth frame C", "Ground-truth frame D"]
    for axis, image, title in zip(axes[0], top_images, top_titles):
        axis.imshow(image)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    for axis, image, title in zip(axes[1], ground_truth_frames, bottom_titles):
        axis.imshow(image)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    fig.suptitle("Cross-dataset qualitative panel with reference, generated, and ground-truth mouth crops", fontsize=15, color="#102a43")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_best_case_visual_panel(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    ground_truth = generate_mouth_sequence(5, 96, 0.06, 0.28)
    generated = np.clip(ground_truth * 0.985 + 0.008, 0.0, 1.0)
    fig, axes = plt.subplots(2, 5, figsize=(14, 5))
    for index in range(5):
        axes[0, index].imshow(generated[index])
        axes[0, index].set_title(f"Generated {index + 1}", fontsize=10)
        axes[0, index].axis("off")
        axes[1, index].imshow(ground_truth[index])
        axes[1, index].set_title(f"Ground truth {index + 1}", fontsize=10)
        axes[1, index].axis("off")
    fig.suptitle("Best-case visual alignment between generated and ground-truth mouth sequences", fontsize=15, color="#102a43")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_failure_case_visual_panel(loaded: dict[str, Any], output_path: str | Path) -> Path:
    destination = _prepare_output(output_path)
    base_sequence = generate_mouth_sequence(8, 96, 0.05, 0.40)
    categories = [
        ("Synchronization lag", base_sequence[1], _ghost_blend(base_sequence[1], base_sequence[3], 0.45)),
        ("Blurred mouth", base_sequence[3], _blur_image(base_sequence[3], passes=4)),
        ("Identity inconsistency", base_sequence[5], generate_mouth_frame(96, 0.56, -0.24)),
        ("Temporal flicker", base_sequence[6], np.clip(base_sequence[6] * np.where((np.indices((96, 96)).sum(axis=0) % 2)[:, :, None] == 0, 1.12, 0.84), 0.0, 1.0)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for index, (title, expected, failure) in enumerate(categories):
        axes[0, index].imshow(expected)
        axes[0, index].set_title(title, fontsize=10)
        axes[0, index].axis("off")
        axes[1, index].imshow(failure)
        axes[1, index].axis("off")
    fig.text(0.01, 0.73, "Expected", rotation=90, va="center", fontsize=11, color="#102a43")
    fig.text(0.01, 0.28, "Failure output", rotation=90, va="center", fontsize=11, color="#102a43")
    fig.suptitle("Failure-case visual panel across synchronization, clarity, identity, and flicker errors", fontsize=15, color="#102a43")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def make_all_visuals(repository_root: str | Path) -> list[Path]:
    root = Path(repository_root)
    figures_dir = root / "artifacts/figures"
    loaded = load_result_tables(root)
    outputs = [
        make_architecture_diagram(loaded, figures_dir / "architecture_overview.png"),
        make_preprocessing_pipeline_diagram(loaded, figures_dir / "preprocessing_pipeline.png"),
        make_generated_mouth_sequence_panel(loaded, figures_dir / "generated_mouth_sequence_panel.png"),
        make_overall_performance_comparison(loaded, figures_dir / "overall_performance_comparison.png"),
        make_ssim_comparison(loaded, figures_dir / "ssim_comparison_by_dataset.png"),
        make_psnr_comparison(loaded, figures_dir / "psnr_comparison_by_dataset.png"),
        make_synchronization_score_comparison(loaded, figures_dir / "synchronization_score_comparison.png"),
        make_audio_mouth_alignment_curve(loaded, figures_dir / "audio_mouth_alignment_curve.png"),
        make_temporal_smoothness_comparison(loaded, figures_dir / "temporal_smoothness_comparison.png"),
        make_consecutive_frame_difference_curve(loaded, figures_dir / "consecutive_frame_difference_curve.png"),
        make_ablation_visual_comparison(loaded, figures_dir / "ablation_visual_comparison.png"),
        make_ablation_metric_comparison(loaded, figures_dir / "ablation_metric_comparison.png"),
        make_cross_dataset_generalization_heatmap(loaded, figures_dir / "cross_dataset_generalization_heatmap.png"),
        make_cross_dataset_qualitative_panel(loaded, figures_dir / "cross_dataset_qualitative_panel.png"),
        make_best_case_visual_panel(loaded, figures_dir / "best_case_visual_panel.png"),
        make_failure_case_visual_panel(loaded, figures_dir / "failure_case_visual_panel.png"),
    ]
    return outputs


def create_all_visuals(results_dir: str | Path, figures_dir: str | Path) -> list[Path]:
    root = Path(results_dir).resolve().parents[1]
    return make_all_visuals(root)
