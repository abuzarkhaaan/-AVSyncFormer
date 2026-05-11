from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import h5py
except ModuleNotFoundError:
    from avsyncformer import h5py_compat as h5py

from avsyncformer.config import load_config
from avsyncformer.evaluation import build_result_frames, evaluate_split, load_model_from_checkpoint, save_result_frames, write_results_database
from avsyncformer.io_utils import load_torch, save_csv, save_h5, save_json, save_npy
from avsyncformer.paths import ensure_project_dirs
from avsyncformer.synthetic_data import build_demo_bundle
from avsyncformer.training import train_model
from avsyncformer.visualization import create_all_visuals


def _frame_to_image(frame: np.ndarray) -> Image.Image:
    array = np.transpose(np.clip(frame, 0.0, 1.0), (1, 2, 0))
    return Image.fromarray((array * 255.0).astype(np.uint8))


def _write_compatibility_h5(checkpoint_payload: dict[str, object], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(target_path, "w") as handle:
        metadata = handle.create_group("metadata")
        metadata.create_dataset("project_name", data=np.bytes_(checkpoint_payload["config"]["project_name"]))
        metadata.create_dataset("epoch", data=np.asarray([checkpoint_payload["epoch"]], dtype=np.int32))
        config_group = metadata.create_group("config")
        for key, value in checkpoint_payload["config"].items():
            dataset_value = np.asarray([value]) if isinstance(value, str) else np.asarray([value], dtype=np.float32)
            if isinstance(value, str):
                config_group.create_dataset(key, data=np.bytes_(value))
            else:
                config_group.create_dataset(key, data=dataset_value)
        metrics_group = handle.create_group("metrics")
        for key, value in checkpoint_payload["metrics"].items():
            metrics_group.create_dataset(key, data=np.asarray([value], dtype=np.float32))
        weights_group = handle.create_group("model_weights")
        for name, tensor in checkpoint_payload["model_state_dict"].items():
            current_group = weights_group
            parts = name.split(".")
            for part in parts[:-1]:
                current_group = current_group.require_group(part)
            current_group.create_dataset(parts[-1], data=tensor.detach().cpu().numpy())


def _write_contact_sheet(reference: np.ndarray, target_sequence: np.ndarray, generated_sequence: np.ndarray, output_path: Path) -> None:
    frames = [
        _frame_to_image(reference),
        _frame_to_image(target_sequence[0]),
        _frame_to_image(generated_sequence[0]),
        _frame_to_image(target_sequence[-1]),
        _frame_to_image(generated_sequence[-1]),
    ]
    canvas = Image.new("RGB", (frames[0].width * len(frames), frames[0].height))
    for index, frame in enumerate(frames):
        canvas.paste(frame, (index * frame.width, 0))
    canvas.save(output_path)


def main() -> None:
    ensure_project_dirs(ROOT)
    config = load_config(ROOT / "configs/demo.yaml")
    bundle = build_demo_bundle(config)
    training_result = train_model(
        config=config,
        train_split=bundle["train"],
        validation_split=bundle["validation"],
        checkpoint_path=ROOT / "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt",
        history_csv_path=ROOT / "artifacts/logs/demo_training_history.csv",
        history_json_path=ROOT / "artifacts/logs/demo_training_history.json",
    )
    save_csv(ROOT / "artifacts/results/training_history.csv", training_result["history"])
    save_json(ROOT / "artifacts/results/training_history.json", training_result["history"].to_dict(orient="records"))
    model, _, checkpoint_payload, device = load_model_from_checkpoint(ROOT / "artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt")
    miracl_result = evaluate_split(model, bundle["test"], device=device)
    lrw_result = evaluate_split(model, bundle["lrw_test"], device=device)
    crema_result = evaluate_split(model, bundle["crema_d_test"], device=device)
    split_metrics = {
        "MIRACL-VC1": miracl_result["metrics"],
        "LRW": lrw_result["metrics"],
        "CREMA-D": crema_result["metrics"],
    }
    result_frames = build_result_frames(split_metrics)
    save_result_frames(result_frames, ROOT / "artifacts/results")
    write_results_database(result_frames, ROOT / "artifacts/databases/avsyncformer_results.sqlite")
    test_audio = np.asarray(bundle["test"]["audio_features"], dtype=np.float32)
    test_reference = np.asarray(bundle["test"]["reference_images"], dtype=np.float32)
    test_target = np.asarray(bundle["test"]["target_sequences"], dtype=np.float32)
    test_generated = np.asarray(miracl_result["generated"], dtype=np.float32)
    save_npy(ROOT / "artifacts/results/demo_predictions.npy", np.transpose(test_generated, (0, 1, 3, 4, 2)).astype(np.float32))
    save_npy(ROOT / "artifacts/arrays/demo_log_mel.npy", test_audio[0])
    save_npy(ROOT / "artifacts/arrays/demo_reference_mouth.npy", test_reference[0])
    save_npy(ROOT / "artifacts/arrays/demo_target_sequence.npy", test_target[0])
    save_npy(ROOT / "artifacts/arrays/demo_generated_sequence.npy", test_generated[0])
    save_h5(
        ROOT / "artifacts/hdf5/demo_predictions.h5",
        {
            "predictions": {
                "generated_frames": np.transpose(test_generated, (0, 1, 3, 4, 2)).astype(np.float32),
                "target_frames": np.transpose(test_target, (0, 1, 3, 4, 2)).astype(np.float32),
                "reference_mouth": np.transpose(test_reference, (0, 2, 3, 1)).astype(np.float32),
                "aligned_audio": test_audio.astype(np.float32),
            },
            "metadata": {
                "sample_id": np.asarray(bundle["test"]["sample_id"], dtype="U"),
                "dataset_name": np.asarray(bundle["test"]["dataset_name"], dtype="U"),
            },
            "metrics": split_metrics["MIRACL-VC1"],
        },
    )
    save_h5(
        ROOT / "artifacts/hdf5/demo_avsyncformer_batch.h5",
        {
            "audio": {"demo_log_mel": test_audio[0]},
            "visual": {"demo_reference_mouth": test_reference[0]},
            "targets": {"demo_target_sequence": test_target[0]},
            "generated": {"demo_generated_sequence": test_generated[0]},
            "metrics": {
                "reconstruction_vector": np.asarray(
                    [
                        split_metrics["MIRACL-VC1"]["psnr"],
                        split_metrics["MIRACL-VC1"]["ssim_approx"],
                        split_metrics["MIRACL-VC1"]["final_score"],
                        split_metrics["MIRACL-VC1"]["temporal_smoothness_error"],
                    ],
                    dtype=np.float32,
                ),
                "synchronization_vector": np.asarray(
                    [
                        split_metrics["MIRACL-VC1"]["audio_mouth_correlation"],
                        split_metrics["MIRACL-VC1"]["shifted_pair_accuracy"],
                        split_metrics["MIRACL-VC1"]["final_score"],
                    ],
                    dtype=np.float32,
                ),
                "temporal_vector": np.asarray(
                    [
                        split_metrics["MIRACL-VC1"]["temporal_smoothness_error"],
                        split_metrics["MIRACL-VC1"]["flicker_index"],
                        split_metrics["MIRACL-VC1"]["motion_consistency_error"],
                    ],
                    dtype=np.float32,
                ),
            },
        },
    )
    _write_compatibility_h5(checkpoint_payload, ROOT / "artifacts/checkpoints/keras_h5/small_avsyncformer_compatibility.h5")
    create_all_visuals(ROOT / "artifacts/results", ROOT / "artifacts/figures")
    _write_contact_sheet(test_reference[0], test_target[0], test_generated[0], ROOT / "artifacts/figures/demo_sequence_contact_sheet.png")
    save_json(ROOT / "artifacts/results/create_artifacts_summary.json", split_metrics)


if __name__ == "__main__":
    main()
