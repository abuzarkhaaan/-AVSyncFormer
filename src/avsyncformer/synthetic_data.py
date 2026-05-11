from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


DATASET_SETTINGS = {
    "MIRACL-VC1": {"frequency_base": 148.0, "identity_base": 0.04, "phase_base": 0.18},
    "LRW": {"frequency_base": 182.0, "identity_base": 0.14, "phase_base": 0.52},
    "CREMA-D": {"frequency_base": 216.0, "identity_base": -0.10, "phase_base": 0.84},
}


@dataclass(frozen=True)
class SyntheticRawSample:
    sample_id: str
    dataset_name: str
    split_name: str
    waveform: np.ndarray
    reference_mouth: np.ndarray
    target_sequence: np.ndarray
    identity_shift: float
    phase: float
    frequency: float


class SyntheticAVSyncDataset(Dataset):
    def __init__(self, split: dict[str, np.ndarray | list[str]]) -> None:
        audio_key = "audio_features" if "audio_features" in split else "audio"
        reference_key = "reference_images" if "reference_images" in split else "reference"
        target_key = "target_sequences" if "target_sequences" in split else "target"
        sample_key = "sample_id" if "sample_id" in split else "sample_ids"
        speaker_key = "speaker_id" if "speaker_id" in split else "speaker_ids" if "speaker_ids" in split else sample_key
        dataset_key = "dataset_name" if "dataset_name" in split else "dataset_names"
        audio = np.asarray(split[audio_key], dtype=np.float32)
        reference = np.asarray(split[reference_key], dtype=np.float32)
        target = np.asarray(split[target_key], dtype=np.float32)
        if reference.ndim == 4 and reference.shape[-1] == 3:
            reference = np.transpose(reference, (0, 3, 1, 2))
        if target.ndim == 5 and target.shape[-1] == 3:
            target = np.transpose(target, (0, 1, 4, 2, 3))
        self.audio_features = torch.from_numpy(audio)
        self.reference_images = torch.from_numpy(reference)
        self.target_sequences = torch.from_numpy(target)
        self.sample_ids = [str(value) for value in np.asarray(split[sample_key]).tolist()]
        self.speaker_ids = [str(value) for value in np.asarray(split[speaker_key]).tolist()]
        self.dataset_names = [str(value) for value in np.asarray(split[dataset_key]).tolist()]

    def __len__(self) -> int:
        return int(self.audio_features.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        return {
            "audio_features": self.audio_features[index],
            "reference_image": self.reference_images[index],
            "target_sequence": self.target_sequences[index],
            "sample_id": self.sample_ids[index],
            "speaker_id": self.speaker_ids[index],
            "dataset_name": self.dataset_names[index],
        }


def _dataset_code(dataset_name: str) -> int:
    return sum((index + 1) * ord(character) for index, character in enumerate(dataset_name))


def _stable_phase(seed: int, dataset_name: str, sample_index: int) -> float:
    return float((seed * 0.031 + _dataset_code(dataset_name) * 0.0017 + sample_index * 0.473) % (2.0 * np.pi))


def _stable_identity_shift(seed: int, dataset_name: str, sample_index: int) -> float:
    base = DATASET_SETTINGS[dataset_name]["identity_base"]
    offset = 0.12 * np.sin(seed * 0.021 + sample_index * 0.611 + _dataset_code(dataset_name) * 0.0009)
    return float(np.clip(base + offset, -0.28, 0.28))


def _stable_frequency(seed: int, dataset_name: str, sample_index: int) -> float:
    base = DATASET_SETTINGS[dataset_name]["frequency_base"]
    wobble = 7.5 * np.sin(seed * 0.017 + sample_index * 0.287 + DATASET_SETTINGS[dataset_name]["phase_base"])
    spread = 2.5 * (sample_index % 4)
    return float(base + wobble + spread)


def _dataset_file_token(dataset_name: str) -> str:
    return dataset_name.lower().replace("-", "_").replace(" ", "_")


def generate_waveform(sample_rate: int, duration_seconds: float, frequency: float, phase: float) -> np.ndarray:
    sample_count = int(round(sample_rate * duration_seconds))
    timeline = np.arange(sample_count, dtype=np.float32) / float(sample_rate)
    mouth_envelope = 0.40 + 0.30 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.7 * timeline + phase))
    prosody = 0.18 * np.sin(2.0 * np.pi * 0.85 * timeline + phase * 0.7)
    carrier = (
        0.72 * np.sin(2.0 * np.pi * frequency * timeline + phase)
        + 0.22 * np.sin(2.0 * np.pi * frequency * 2.0 * timeline + phase * 0.6)
        + 0.12 * np.sin(2.0 * np.pi * frequency * 3.1 * timeline + phase * 1.3)
        + 0.06 * np.sin(2.0 * np.pi * 6.0 * timeline + phase * 0.3)
    )
    waveform = (mouth_envelope + prosody) * carrier
    waveform = waveform / np.maximum(np.abs(waveform).max(), 1e-6)
    return waveform.astype(np.float32)


def generate_mouth_frame(size: int, openness: float, identity_shift: float) -> np.ndarray:
    normalized_openness = float(np.clip(openness, 0.0, 1.0))
    normalized_identity = float(np.clip(identity_shift, -0.3, 0.3))
    skin_color = (
        int(np.clip(206 + 28 * normalized_identity, 0, 255)),
        int(np.clip(168 + 14 * normalized_identity, 0, 255)),
        int(np.clip(150 + 9 * normalized_identity, 0, 255)),
    )
    lip_color = (
        int(np.clip(172 + 24 * normalized_identity, 0, 255)),
        int(np.clip(76 - 18 * normalized_identity, 0, 255)),
        int(np.clip(92 - 22 * normalized_identity, 0, 255)),
    )
    cavity_color = (
        int(np.clip(78 + 6 * normalized_identity, 0, 255)),
        int(np.clip(18 + 3 * normalized_identity, 0, 255)),
        int(np.clip(36 + 4 * normalized_identity, 0, 255)),
    )
    teeth_color = (
        int(np.clip(245 - 8 * normalized_identity, 0, 255)),
        int(np.clip(238 - 6 * normalized_identity, 0, 255)),
        int(np.clip(231 - 5 * normalized_identity, 0, 255)),
    )
    image = Image.new("RGB", (size, size), skin_color)
    draw = ImageDraw.Draw(image)
    upper_shadow_color = tuple(max(component - 12, 0) for component in skin_color)
    draw.rectangle((0, 0, size, int(size * 0.42)), fill=upper_shadow_color)
    outer_left = int(size * 0.21)
    outer_right = int(size * 0.79)
    outer_top = int(size * 0.43)
    outer_bottom = int(size * 0.77)
    draw.ellipse((outer_left, outer_top, outer_right, outer_bottom), fill=lip_color)
    cavity_height = int(size * (0.05 + 0.18 * normalized_openness))
    cavity_top = int(size * 0.58) - cavity_height // 2
    cavity_bottom = cavity_top + cavity_height
    cavity_left = int(size * 0.29)
    cavity_right = int(size * 0.71)
    draw.ellipse((cavity_left, cavity_top, cavity_right, cavity_bottom), fill=cavity_color)
    upper_lip_highlight = tuple(min(component + 18, 255) for component in lip_color)
    draw.arc((outer_left, outer_top + int(size * 0.02), outer_right, int(size * 0.67)), 200, 340, fill=upper_lip_highlight, width=max(1, size // 48))
    if normalized_openness > 0.18:
        teeth_top = cavity_top + max(1, cavity_height // 7)
        teeth_bottom = teeth_top + max(2, cavity_height // 3)
        draw.rounded_rectangle(
            (int(size * 0.33), teeth_top, int(size * 0.67), teeth_bottom),
            radius=max(1, size // 60),
            fill=teeth_color,
        )
    array = np.asarray(image, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x = (xx - size / 2.0) / (size / 2.0)
    y = (yy - size / 2.0) / (size / 2.0)
    vignette = 0.96 - 0.09 * (x**2 + (y + 0.12) ** 2)
    array = np.clip(array * vignette[:, :, None], 0.0, 1.0)
    return array.astype(np.float32)


def generate_mouth_sequence(frames: int, size: int, identity_shift: float, phase: float) -> np.ndarray:
    frame_positions = np.linspace(0.0, 2.0 * np.pi, frames, endpoint=False, dtype=np.float32)
    openness_curve = 0.14 + 0.62 * (0.5 + 0.5 * np.sin(frame_positions + phase))
    emphasis = 0.08 * np.cos(frame_positions * 0.5 - phase * 0.3)
    smooth_curve = np.clip(openness_curve + emphasis, 0.08, 0.90)
    sequence = [generate_mouth_frame(size, float(level), identity_shift) for level in smooth_curve.tolist()]
    return np.stack(sequence, axis=0).astype(np.float32)


def generate_reference_mouth(size: int, identity_shift: float) -> np.ndarray:
    return generate_mouth_frame(size, openness=0.16, identity_shift=identity_shift)


def generate_audio_visual_sample(config, dataset_name: str, sample_index: int) -> dict:
    if dataset_name not in DATASET_SETTINGS:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")
    duration_seconds = config.frames_per_sample / float(config.video_frame_rate)
    phase = _stable_phase(config.seed, dataset_name, sample_index)
    identity_shift = _stable_identity_shift(config.seed, dataset_name, sample_index)
    frequency = _stable_frequency(config.seed, dataset_name, sample_index)
    sample_id = f"{_dataset_file_token(dataset_name)}_demo_{sample_index:04d}"
    waveform = generate_waveform(config.sample_rate, duration_seconds, frequency, phase)
    target_sequence = generate_mouth_sequence(config.frames_per_sample, config.mouth_crop_size, identity_shift, phase)
    reference_mouth = generate_reference_mouth(config.mouth_crop_size, identity_shift)
    return {
        "sample_id": sample_id,
        "dataset_name": dataset_name,
        "waveform": waveform,
        "reference_mouth": reference_mouth,
        "target_sequence": target_sequence,
        "identity_shift": np.float32(identity_shift),
        "phase": np.float32(phase),
        "frequency": np.float32(frequency),
    }


def generate_dataset_split(config, dataset_name: str, split_name: str, sample_count: int) -> dict:
    samples = [generate_audio_visual_sample(config, dataset_name, sample_index=index) for index in range(sample_count)]
    return {
        "waveform": np.stack([sample["waveform"] for sample in samples], axis=0).astype(np.float32),
        "reference": np.stack([sample["reference_mouth"] for sample in samples], axis=0).astype(np.float32),
        "target": np.stack([sample["target_sequence"] for sample in samples], axis=0).astype(np.float32),
        "dataset_name": np.asarray([dataset_name] * sample_count, dtype="U"),
        "split_name": np.asarray([split_name] * sample_count, dtype="U"),
        "sample_id": np.asarray([sample["sample_id"] for sample in samples], dtype="U"),
        "identity_shift": np.asarray([sample["identity_shift"] for sample in samples], dtype=np.float32),
        "phase": np.asarray([sample["phase"] for sample in samples], dtype=np.float32),
        "frequency": np.asarray([sample["frequency"] for sample in samples], dtype=np.float32),
    }


def _slice_processed_split(split: dict[str, np.ndarray], start: int, end: int, split_name: str) -> dict[str, np.ndarray]:
    sliced = {key: value[start:end] if isinstance(value, np.ndarray) else value for key, value in split.items()}
    sample_count = int(sliced["audio"].shape[0])
    sample_ids = [str(value) for value in sliced["sample_id"].tolist()]
    dataset_names = [str(value) for value in sliced["dataset_name"].tolist()]
    speaker_ids = [f"{dataset_names[0].lower().replace('-', '_')}_speaker_{index:03d}" for index in range(start, start + sample_count)]
    return {
        "audio_features": sliced["audio"].astype(np.float32),
        "reference_images": np.transpose(sliced["reference"], (0, 3, 1, 2)).astype(np.float32),
        "target_sequences": np.transpose(sliced["target"], (0, 1, 4, 2, 3)).astype(np.float32),
        "negative_audio": sliced["negative_audio"].astype(np.float32),
        "waveforms": sliced["waveform"].astype(np.float32),
        "sample_ids": sample_ids,
        "sample_id": np.asarray(sample_ids, dtype="U"),
        "speaker_ids": speaker_ids,
        "speaker_id": np.asarray(speaker_ids, dtype="U"),
        "dataset_names": dataset_names,
        "dataset_name": np.asarray(dataset_names, dtype="U"),
        "split_names": [split_name] * sample_count,
    }


def build_demo_bundle(config) -> dict[str, dict[str, np.ndarray | list[str]]]:
    from avsyncformer.preprocessing import build_processed_demo_dataset

    processed = build_processed_demo_dataset(config)
    miracl = processed["MIRACL-VC1"]
    return {
        "train": _slice_processed_split(miracl, 0, 8, "train"),
        "validation": _slice_processed_split(miracl, 8, 10, "validation"),
        "test": _slice_processed_split(miracl, 10, 12, "test"),
        "lrw_test": _slice_processed_split(processed["LRW"], 0, int(processed["LRW"]["audio"].shape[0]), "lrw_test"),
        "crema_d_test": _slice_processed_split(processed["CREMA-D"], 0, int(processed["CREMA-D"]["audio"].shape[0]), "crema_d_test"),
    }
