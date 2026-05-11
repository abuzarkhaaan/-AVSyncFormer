from __future__ import annotations

import math

import numpy as np


def _hz_to_mel(frequency_hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(frequency_hz, dtype=np.float32) / 700.0)


def _mel_to_hz(mel_value: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel_value, dtype=np.float32) / 2595.0) - 1.0)


def _mel_filterbank(sample_rate: int, n_fft: int, mel_bins: int) -> np.ndarray:
    mel_points = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sample_rate / 2.0), mel_bins + 2, dtype=np.float32)
    hz_points = _mel_to_hz(mel_points)
    bin_indices = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    filterbank = np.zeros((mel_bins, n_fft // 2 + 1), dtype=np.float32)
    for mel_index in range(mel_bins):
        left = int(bin_indices[mel_index])
        center = int(max(bin_indices[mel_index + 1], left + 1))
        right = int(max(bin_indices[mel_index + 2], center + 1))
        for column in range(left, min(center, filterbank.shape[1])):
            filterbank[mel_index, column] = (column - left) / max(center - left, 1)
        for column in range(center, min(right, filterbank.shape[1])):
            filterbank[mel_index, column] = (right - column) / max(right - center, 1)
    normalization = np.maximum(filterbank.sum(axis=1, keepdims=True), 1e-6)
    return filterbank / normalization


def normalize_image_sequence(sequence: np.ndarray) -> np.ndarray:
    array = np.asarray(sequence, dtype=np.float32)
    if float(np.max(array)) > 1.0:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0).astype(np.float32)


def compute_simple_log_mel(waveform: np.ndarray, sample_rate: int, mel_bins: int, window_ms: int, hop_ms: int) -> np.ndarray:
    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    frame_length = max(1, int(round(sample_rate * window_ms / 1000.0)))
    hop_length = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    n_fft = 1 << math.ceil(math.log2(frame_length))
    if audio.shape[0] < frame_length:
        audio = np.pad(audio, (0, frame_length - audio.shape[0]), mode="edge")
    frame_count = 1 + max(0, (audio.shape[0] - frame_length) // hop_length)
    frames = np.stack([audio[index * hop_length : index * hop_length + frame_length] for index in range(frame_count)], axis=0)
    window = np.hanning(frame_length).astype(np.float32)
    spectrum = np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)
    power = (np.abs(spectrum) ** 2).astype(np.float32)
    mel_bank = _mel_filterbank(sample_rate, n_fft, mel_bins)
    mel_energy = mel_bank @ power.T
    log_mel = np.log(mel_energy + 1e-6).astype(np.float32)
    mean = log_mel.mean(axis=1, keepdims=True)
    std = np.clip(log_mel.std(axis=1, keepdims=True), 1e-6, None)
    normalized = (log_mel - mean) / std
    return normalized.astype(np.float32)


def align_audio_to_video(log_mel: np.ndarray, frames: int) -> np.ndarray:
    mel = np.asarray(log_mel, dtype=np.float32)
    if mel.ndim != 2:
        raise ValueError("log_mel must have shape mel_bins x time_steps")
    time_steps = mel.shape[1]
    if time_steps == 1:
        return np.repeat(mel.T, repeats=frames, axis=0).astype(np.float32)
    source_positions = np.linspace(0.0, 1.0, time_steps, dtype=np.float32)
    target_positions = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    aligned = np.stack([np.interp(target_positions, source_positions, mel[mel_index]) for mel_index in range(mel.shape[0])], axis=1)
    return aligned.astype(np.float32)


def make_shifted_negative_audio(aligned_audio: np.ndarray, shift: int) -> np.ndarray:
    audio = np.asarray(aligned_audio, dtype=np.float32)
    if audio.ndim != 2:
        raise ValueError("aligned_audio must have shape frames x mel_bins")
    if shift < 1:
        raise ValueError("shift must be at least one")
    negatives = [np.roll(audio, offset, axis=0) for offset in range(1, shift + 1)]
    return np.stack(negatives, axis=0).astype(np.float32)


def prepare_model_sample(config, dataset_name: str, split_name: str, sample_index: int) -> dict:
    from avsyncformer.synthetic_data import generate_audio_visual_sample

    raw_sample = generate_audio_visual_sample(config, dataset_name, sample_index)
    log_mel = compute_simple_log_mel(
        waveform=raw_sample["waveform"],
        sample_rate=config.sample_rate,
        mel_bins=config.mel_bins,
        window_ms=config.audio_window_ms,
        hop_ms=config.audio_hop_ms,
    )
    aligned_audio = align_audio_to_video(log_mel, config.frames_per_sample)
    negative_audio = make_shifted_negative_audio(aligned_audio, config.negative_pairs)
    reference = normalize_image_sequence(raw_sample["reference_mouth"])
    target = normalize_image_sequence(raw_sample["target_sequence"])
    return {
        "audio": aligned_audio.astype(np.float32),
        "reference": reference.astype(np.float32),
        "target": target.astype(np.float32),
        "negative_audio": negative_audio.astype(np.float32),
        "dataset_name": np.str_(dataset_name),
        "split_name": np.str_(split_name),
        "sample_id": np.str_(raw_sample["sample_id"]),
        "waveform": raw_sample["waveform"].astype(np.float32),
        "log_mel": log_mel.astype(np.float32),
    }


def build_processed_demo_dataset(config) -> dict:
    dataset_counts = {"MIRACL-VC1": 12, "LRW": 10, "CREMA-D": 8}
    processed: dict[str, dict[str, np.ndarray]] = {}
    for dataset_name, sample_count in dataset_counts.items():
        samples = [prepare_model_sample(config, dataset_name, "demo", sample_index) for sample_index in range(sample_count)]
        processed[dataset_name] = {
            "audio": np.stack([sample["audio"] for sample in samples], axis=0).astype(np.float32),
            "reference": np.stack([sample["reference"] for sample in samples], axis=0).astype(np.float32),
            "target": np.stack([sample["target"] for sample in samples], axis=0).astype(np.float32),
            "negative_audio": np.stack([sample["negative_audio"] for sample in samples], axis=0).astype(np.float32),
            "dataset_name": np.asarray([sample["dataset_name"] for sample in samples], dtype="U"),
            "split_name": np.asarray([sample["split_name"] for sample in samples], dtype="U"),
            "sample_id": np.asarray([sample["sample_id"] for sample in samples], dtype="U"),
            "waveform": np.stack([sample["waveform"] for sample in samples], axis=0).astype(np.float32),
            "log_mel": np.stack([sample["log_mel"] for sample in samples], axis=0).astype(np.float32),
        }
    return processed
