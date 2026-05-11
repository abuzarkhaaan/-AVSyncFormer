from __future__ import annotations

from pathlib import Path

import numpy as np

from avsyncformer.config import load_config
from avsyncformer.metrics import compute_audio_mouth_correlation, compute_final_score, compute_flicker_index, compute_motion_consistency_error, compute_psnr, compute_shifted_pair_accuracy, compute_ssim_approx, compute_temporal_smoothness_error, summarize_demo_metrics
from avsyncformer.preprocessing import prepare_model_sample


def test_metrics_for_identical_sequences() -> None:
    target = np.full((1, 3, 3, 96, 96), 0.5, dtype=np.float32)
    audio = np.full((1, 3, 80), 0.5, dtype=np.float32)
    negative_audio = np.roll(audio[:, None, :, :], shift=1, axis=2).repeat(4, axis=1)
    assert compute_psnr(target, target) > 70.0
    assert compute_ssim_approx(target, target) > 0.99
    assert compute_temporal_smoothness_error(target, target) == 0.0
    assert compute_flicker_index(target) == 0.0
    assert compute_motion_consistency_error(target, target) == 0.0
    score = compute_final_score(
        psnr=compute_psnr(target, target),
        ssim=compute_ssim_approx(target, target),
        temporal_smoothness_error=0.0,
        flicker_index=0.0,
        motion_consistency_error=0.0,
        audio_mouth_correlation=0.0,
        shifted_pair_accuracy=1.0,
    )
    assert score > 0.8
    summary = summarize_demo_metrics(audio, target, target, negative_audio)
    assert summary["final_score"] > 0.7


def test_metrics_detect_change_and_alignment_behavior() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs/demo.yaml")
    sample = prepare_model_sample(config, "MIRACL-VC1", "demo", 1)
    predicted = np.transpose(sample["target"], (0, 3, 1, 2))[None, ...].copy()
    predicted[:, 8:20, :, 42:56, 24:72] *= 0.75
    target = np.transpose(sample["target"], (0, 3, 1, 2))[None, ...]
    audio = sample["audio"][None, ...]
    negative_audio = sample["negative_audio"][None, ...]
    assert compute_psnr(predicted, target) < compute_psnr(target, target)
    assert compute_ssim_approx(predicted, target) < compute_ssim_approx(target, target)
    assert compute_temporal_smoothness_error(predicted, target) > 0.0
    assert compute_flicker_index(predicted) >= 0.0
    assert compute_motion_consistency_error(predicted, target) > 0.0
    correlation = compute_audio_mouth_correlation(audio, target)
    shifted_accuracy = compute_shifted_pair_accuracy(audio, target, negative_audio)
    assert -1.0 <= correlation <= 1.0
    assert 0.0 <= shifted_accuracy <= 1.0
