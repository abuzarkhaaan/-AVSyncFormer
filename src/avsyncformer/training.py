from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from avsyncformer.config import AVSyncFormerConfig
from avsyncformer.io_utils import load_npz, save_csv, save_h5, save_json, save_npy, save_torch
from avsyncformer.losses import total_avsyncformer_loss
from avsyncformer.metrics import summarize_demo_metrics
from avsyncformer.model import SmallAVSyncFormer
from avsyncformer.seed import set_global_seed


class AVSyncFormerDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray | list[str]]) -> None:
        audio_key = "audio" if "audio" in arrays else "audio_features"
        reference_key = "reference" if "reference" in arrays else "reference_images"
        target_key = "target" if "target" in arrays else "target_sequences"
        negative_key = "negative_audio"
        sample_key = "sample_id" if "sample_id" in arrays else "sample_ids"
        dataset_key = "dataset_name" if "dataset_name" in arrays else "dataset_names"
        split_key = "split_name" if "split_name" in arrays else "split_names" if "split_names" in arrays else None
        audio = np.asarray(arrays[audio_key], dtype=np.float32)
        reference = np.asarray(arrays[reference_key], dtype=np.float32)
        target = np.asarray(arrays[target_key], dtype=np.float32)
        negative_audio = np.asarray(arrays[negative_key], dtype=np.float32)
        if reference.ndim == 4 and reference.shape[-1] == 3:
            reference = np.transpose(reference, (0, 3, 1, 2))
        if target.ndim == 5 and target.shape[-1] == 3:
            target = np.transpose(target, (0, 1, 4, 2, 3))
        self.audio = torch.from_numpy(audio)
        self.reference = torch.from_numpy(reference)
        self.target = torch.from_numpy(target)
        self.negative_audio = torch.from_numpy(negative_audio)
        self.sample_ids = [str(value) for value in np.asarray(arrays[sample_key]).tolist()]
        self.dataset_names = [str(value) for value in np.asarray(arrays[dataset_key]).tolist()]
        if split_key is None:
            self.split_names = ["demo"] * len(self.sample_ids)
        else:
            self.split_names = [str(value) for value in np.asarray(arrays[split_key]).tolist()]

    def __len__(self) -> int:
        return int(self.audio.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        return {
            "audio": self.audio[index],
            "reference": self.reference[index],
            "target": self.target[index],
            "negative_audio": self.negative_audio[index],
            "sample_id": self.sample_ids[index],
            "dataset_name": self.dataset_names[index],
            "split_name": self.split_names[index],
        }


def load_npz_dataset(path: str | Path) -> dict[str, np.ndarray]:
    return load_npz(path)


def create_data_loader(dataset: AVSyncFormerDataset | dict[str, np.ndarray | list[str]], batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    wrapped = dataset if isinstance(dataset, AVSyncFormerDataset) else AVSyncFormerDataset(dataset)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(wrapped, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _default_device() -> torch.device:
    return torch.device("cpu")


def _slice_arrays(arrays: dict[str, np.ndarray], start: int, end: int, split_name: str) -> dict[str, np.ndarray]:
    return {
        "audio": arrays["audio"][start:end].astype(np.float32),
        "reference": arrays["reference"][start:end].astype(np.float32),
        "target": arrays["target"][start:end].astype(np.float32),
        "negative_audio": arrays["negative_audio"][start:end].astype(np.float32),
        "sample_id": arrays["sample_id"][start:end].astype("U"),
        "dataset_name": arrays["dataset_name"][start:end].astype("U"),
        "split_name": np.asarray([split_name] * (end - start), dtype="U"),
    }


def _batch_to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch["audio"].to(device),
        batch["reference"].to(device),
        batch["target"].to(device),
        batch["negative_audio"].to(device),
    )


def _aggregate_records(records: list[dict[str, float]]) -> dict[str, float]:
    frame = pd.DataFrame(records)
    return {column: float(frame[column].mean()) for column in frame.columns}


def train_one_epoch(
    model: SmallAVSyncFormer,
    data_loader: DataLoader,
    optimizer: AdamW,
    config: AVSyncFormerConfig,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    records: list[dict[str, float]] = []
    for batch in data_loader:
        audio, reference, target, negative_audio = _batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(audio, reference, negative_audio=negative_audio)
        loss_bundle = total_avsyncformer_loss(outputs, target, config)
        loss_bundle["total"].backward()
        optimizer.step()
        metrics = summarize_demo_metrics(
            audio.detach().cpu().numpy(),
            outputs["generated_frames"].detach().cpu().numpy(),
            target.detach().cpu().numpy(),
            negative_audio.detach().cpu().numpy(),
        )
        records.append({"total_loss": float(loss_bundle["total"].detach().cpu().item()), **{key: float(value) for key, value in loss_bundle.items() if key != "total"}, **metrics})
    return _aggregate_records(records)


def evaluate_one_epoch(
    model: SmallAVSyncFormer,
    data_loader: DataLoader,
    config: AVSyncFormerConfig,
    device: torch.device,
    collect_outputs: bool = False,
) -> dict[str, Any]:
    model.eval()
    records: list[dict[str, float]] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    references: list[np.ndarray] = []
    audios: list[np.ndarray] = []
    sample_ids: list[str] = []
    dataset_names: list[str] = []
    with torch.no_grad():
        for batch in data_loader:
            audio, reference, target, negative_audio = _batch_to_device(batch, device)
            outputs = model(audio, reference, negative_audio=negative_audio)
            loss_bundle = total_avsyncformer_loss(outputs, target, config)
            metrics = summarize_demo_metrics(
                audio.detach().cpu().numpy(),
                outputs["generated_frames"].detach().cpu().numpy(),
                target.detach().cpu().numpy(),
                negative_audio.detach().cpu().numpy(),
            )
            records.append({"total_loss": float(loss_bundle["total"].detach().cpu().item()), **{key: float(value) for key, value in loss_bundle.items() if key != "total"}, **metrics})
            if collect_outputs:
                predictions.append(outputs["generated_frames"].detach().cpu().numpy())
                targets.append(target.detach().cpu().numpy())
                references.append(reference.detach().cpu().numpy())
                audios.append(audio.detach().cpu().numpy())
                sample_ids.extend([str(value) for value in batch["sample_id"]])
                dataset_names.extend([str(value) for value in batch["dataset_name"]])
    summary = _aggregate_records(records)
    result: dict[str, Any] = {"metrics": summary}
    if collect_outputs:
        result.update(
            {
                "predictions": np.concatenate(predictions, axis=0),
                "targets": np.concatenate(targets, axis=0),
                "references": np.concatenate(references, axis=0),
                "audio": np.concatenate(audios, axis=0),
                "sample_ids": sample_ids,
                "dataset_names": dataset_names,
            }
        )
    return result


def _fit_model(
    config: AVSyncFormerConfig,
    train_split: dict[str, np.ndarray | list[str]],
    validation_split: dict[str, np.ndarray | list[str]],
    checkpoint_path: str | Path | None,
    history_csv_path: str | Path | None,
    history_json_path: str | Path | None,
    device: torch.device | None,
) -> dict[str, Any]:
    set_global_seed(config.seed)
    runtime_device = _default_device() if device is None else device
    model = SmallAVSyncFormer(config).to(runtime_device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    train_loader = create_data_loader(train_split, batch_size=config.batch_size, shuffle=True, seed=config.seed)
    validation_loader = create_data_loader(validation_split, batch_size=config.batch_size, shuffle=False, seed=config.seed)
    history_rows: list[dict[str, float]] = []
    best_checkpoint: dict[str, Any] | None = None
    best_score = float("-inf")
    for epoch in range(1, config.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, config, runtime_device)
        validation_result = evaluate_one_epoch(model, validation_loader, config, runtime_device, collect_outputs=False)
        validation_metrics = validation_result["metrics"]
        row = {"epoch": float(epoch)}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"validation_{key}": value for key, value in validation_metrics.items()})
        history_rows.append(row)
        if validation_metrics["final_score"] >= best_score:
            best_score = validation_metrics["final_score"]
            best_checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": config.to_dict(),
                "epoch": epoch,
                "metrics": validation_metrics,
                "history": history_rows,
            }
    if best_checkpoint is None:
        best_checkpoint = {
            "model_state_dict": model.state_dict(),
            "config": config.to_dict(),
            "epoch": config.epochs,
            "metrics": history_rows[-1] if history_rows else {},
            "history": history_rows,
        }
    if checkpoint_path is not None:
        save_torch(checkpoint_path, best_checkpoint)
    history_frame = pd.DataFrame(history_rows)
    if history_csv_path is not None:
        save_csv(history_csv_path, history_frame)
    if history_json_path is not None:
        save_json(history_json_path, history_rows)
    return {
        "model": model,
        "checkpoint": best_checkpoint,
        "history": history_frame,
        "device": runtime_device,
    }


def train_model(
    config: AVSyncFormerConfig,
    train_split: dict[str, np.ndarray | list[str]],
    validation_split: dict[str, np.ndarray | list[str]],
    checkpoint_path: str | Path | None = None,
    history_csv_path: str | Path | None = None,
    history_json_path: str | Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    return _fit_model(config, train_split, validation_split, checkpoint_path, history_csv_path, history_json_path, device)


def generate_sequences(model: SmallAVSyncFormer, split: dict[str, np.ndarray | list[str]], device: torch.device | None = None) -> np.ndarray:
    runtime_device = _default_device() if device is None else device
    loader = create_data_loader(split, batch_size=1, shuffle=False, seed=0)
    result = evaluate_one_epoch(model, loader, model.config, runtime_device, collect_outputs=True)
    return result["predictions"]


def run_demo_training(config: AVSyncFormerConfig, repository_root: str | Path) -> dict[str, Any]:
    root = Path(repository_root)
    npz_path = root / "data/processed/npy/miracl_vc1_demo_samples.npz"
    arrays = load_npz_dataset(npz_path)
    train_split = _slice_arrays(arrays, 0, 8, "train")
    validation_split = _slice_arrays(arrays, 8, 10, "validation")
    test_split = _slice_arrays(arrays, 10, 12, "test")
    training_result = _fit_model(
        config=config,
        train_split=train_split,
        validation_split=validation_split,
        checkpoint_path=root / "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt",
        history_csv_path=root / "artifacts/results/training_history.csv",
        history_json_path=root / "artifacts/results/training_history.json",
        device=torch.device("cpu"),
    )
    best_model = SmallAVSyncFormer(config).to(torch.device("cpu"))
    best_model.load_state_dict(training_result["checkpoint"]["model_state_dict"])
    test_loader = create_data_loader(test_split, batch_size=config.batch_size, shuffle=False, seed=config.seed)
    evaluation_result = evaluate_one_epoch(best_model, test_loader, config, torch.device("cpu"), collect_outputs=True)
    predictions = np.transpose(evaluation_result["predictions"], (0, 1, 3, 4, 2)).astype(np.float32)
    targets = np.transpose(evaluation_result["targets"], (0, 1, 3, 4, 2)).astype(np.float32)
    references = np.transpose(evaluation_result["references"], (0, 2, 3, 1)).astype(np.float32)
    save_npy(root / "artifacts/results/demo_predictions.npy", predictions)
    save_h5(
        root / "artifacts/hdf5/demo_predictions.h5",
        {
            "predictions": {
                "generated_frames": predictions,
                "target_frames": targets,
                "reference_mouth": references,
                "aligned_audio": evaluation_result["audio"],
            },
            "metadata": {
                "sample_id": np.asarray(evaluation_result["sample_ids"], dtype="U"),
                "dataset_name": np.asarray(evaluation_result["dataset_names"], dtype="U"),
            },
            "metrics": evaluation_result["metrics"],
        },
    )
    return {
        "model": best_model,
        "checkpoint": training_result["checkpoint"],
        "history": training_result["history"],
        "test_metrics": evaluation_result["metrics"],
        "predictions": predictions,
        "targets": targets,
        "references": references,
        "audio": evaluation_result["audio"],
    }
