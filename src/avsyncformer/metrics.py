from __future__ import annotations

import numpy as np


def _to_btchw(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    if values.ndim == 5:
        if values.shape[2] == 3:
            return values
        if values.shape[-1] == 3:
            return np.transpose(values, (0, 1, 4, 2, 3))
    if values.ndim == 4:
        if values.shape[1] == 3:
            return values[None, ...]
        if values.shape[-1] == 3:
            return np.transpose(values[None, ...], (0, 1, 4, 2, 3))
    if values.ndim == 3 and values.shape[0] == 3:
        return values[None, None, ...]
    if values.ndim == 3 and values.shape[-1] == 3:
        return np.transpose(values[None, None, ...], (0, 1, 4, 2, 3))
    raise ValueError("Expected arrays with three channels")


def _mouth_signal(sequence: np.ndarray) -> np.ndarray:
    frames = _to_btchw(sequence)
    return (1.0 - frames[:, :, :, 38:74, 18:78].mean(axis=(2, 3, 4))).astype(np.float32)


def _audio_signal(audio_features: np.ndarray) -> np.ndarray:
    values = np.asarray(audio_features, dtype=np.float32)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim == 4:
        values = values.reshape(values.shape[0], values.shape[1], values.shape[2] * values.shape[3])
    return values.mean(axis=-1).astype(np.float32)


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = np.linalg.norm(left_centered) * np.linalg.norm(right_centered)
    if denominator < 1e-8:
        return 0.0
    return float(np.dot(left_centered, right_centered) / denominator)


def compute_psnr(predicted_frames: np.ndarray, target_frames: np.ndarray, data_range: float = 1.0) -> float:
    predicted = _to_btchw(predicted_frames)
    target = _to_btchw(target_frames)
    mse = float(np.mean((predicted - target) ** 2))
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(max(mse, 1e-8)))


def compute_ssim_approx(predicted_frames: np.ndarray, target_frames: np.ndarray) -> float:
    predicted = _to_btchw(predicted_frames)
    target = _to_btchw(target_frames)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_pred = predicted.mean(axis=(-1, -2), keepdims=True)
    mu_target = target.mean(axis=(-1, -2), keepdims=True)
    sigma_pred = ((predicted - mu_pred) ** 2).mean(axis=(-1, -2), keepdims=True)
    sigma_target = ((target - mu_target) ** 2).mean(axis=(-1, -2), keepdims=True)
    sigma_cross = ((predicted - mu_pred) * (target - mu_target)).mean(axis=(-1, -2), keepdims=True)
    numerator = (2.0 * mu_pred * mu_target + c1) * (2.0 * sigma_cross + c2)
    denominator = (mu_pred**2 + mu_target**2 + c1) * (sigma_pred + sigma_target + c2)
    similarity = numerator / np.clip(denominator, 1e-8, None)
    return float(similarity.mean())


def compute_temporal_smoothness_error(predicted_frames: np.ndarray, target_frames: np.ndarray) -> float:
    predicted = _to_btchw(predicted_frames)
    target = _to_btchw(target_frames)
    predicted_delta = np.diff(predicted, axis=1)
    target_delta = np.diff(target, axis=1)
    return float(np.mean(np.abs(predicted_delta - target_delta)))


def compute_flicker_index(predicted_frames: np.ndarray) -> float:
    predicted = _to_btchw(predicted_frames)
    return float(np.mean(np.abs(np.diff(predicted, axis=1))))


def compute_motion_consistency_error(predicted_frames: np.ndarray, target_frames: np.ndarray) -> float:
    predicted_motion = np.diff(_mouth_signal(predicted_frames), axis=1)
    target_motion = np.diff(_mouth_signal(target_frames), axis=1)
    return float(np.mean(np.abs(predicted_motion - target_motion)))


def compute_audio_mouth_correlation(audio_features: np.ndarray, mouth_sequence: np.ndarray) -> float:
    audio_signal = _audio_signal(audio_features)
    mouth_signal = _mouth_signal(mouth_sequence)
    correlations = [_safe_correlation(audio_signal[index], mouth_signal[index]) for index in range(audio_signal.shape[0])]
    return float(np.mean(correlations))


def compute_shifted_pair_accuracy(audio_features: np.ndarray, mouth_sequence: np.ndarray, negative_audio: np.ndarray) -> float:
    positive_audio = _audio_signal(audio_features)
    mouth_signal = _mouth_signal(mouth_sequence)
    negatives = np.asarray(negative_audio, dtype=np.float32)
    if negatives.ndim == 3:
        negatives = negatives[None, ...]
    positive_scores = np.asarray(
        [_safe_correlation(positive_audio[index], mouth_signal[index]) for index in range(positive_audio.shape[0])],
        dtype=np.float32,
    )
    negative_scores = np.asarray(
        [
            [_safe_correlation(negatives[index, negative_index].mean(axis=-1), mouth_signal[index]) for negative_index in range(negatives.shape[1])]
            for index in range(negatives.shape[0])
        ],
        dtype=np.float32,
    )
    comparisons = positive_scores[:, None] > negative_scores
    return float(comparisons.mean())


def compute_final_score(
    psnr: float,
    ssim: float,
    temporal_smoothness_error: float,
    flicker_index: float,
    motion_consistency_error: float,
    audio_mouth_correlation: float,
    shifted_pair_accuracy: float,
) -> float:
    reconstruction_score = 0.5 * (np.clip(psnr / 32.0, 0.0, 1.0) + np.clip(ssim, 0.0, 1.0))
    synchronization_score = 0.5 * (((np.clip(audio_mouth_correlation, -1.0, 1.0) + 1.0) / 2.0) + np.clip(shifted_pair_accuracy, 0.0, 1.0))
    temporal_score = 1.0 - np.clip((temporal_smoothness_error + flicker_index + motion_consistency_error) / 3.0, 0.0, 1.0)
    return float(0.4 * reconstruction_score + 0.35 * synchronization_score + 0.25 * temporal_score)


def summarize_demo_metrics(
    audio_features: np.ndarray,
    predicted_frames: np.ndarray,
    target_frames: np.ndarray,
    negative_audio: np.ndarray,
) -> dict[str, float]:
    psnr = compute_psnr(predicted_frames, target_frames)
    ssim = compute_ssim_approx(predicted_frames, target_frames)
    temporal_smoothness_error = compute_temporal_smoothness_error(predicted_frames, target_frames)
    flicker_index = compute_flicker_index(predicted_frames)
    motion_consistency_error = compute_motion_consistency_error(predicted_frames, target_frames)
    audio_mouth_correlation = compute_audio_mouth_correlation(audio_features, predicted_frames)
    shifted_pair_accuracy = compute_shifted_pair_accuracy(audio_features, predicted_frames, negative_audio)
    final_score = compute_final_score(
        psnr=psnr,
        ssim=ssim,
        temporal_smoothness_error=temporal_smoothness_error,
        flicker_index=flicker_index,
        motion_consistency_error=motion_consistency_error,
        audio_mouth_correlation=audio_mouth_correlation,
        shifted_pair_accuracy=shifted_pair_accuracy,
    )
    return {
        "psnr": psnr,
        "ssim_approx": ssim,
        "temporal_smoothness_error": temporal_smoothness_error,
        "flicker_index": flicker_index,
        "motion_consistency_error": motion_consistency_error,
        "audio_mouth_correlation": audio_mouth_correlation,
        "shifted_pair_accuracy": shifted_pair_accuracy,
        "final_score": final_score,
    }
