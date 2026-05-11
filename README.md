# Small AVSyncFormer

Small AVSyncFormer is a compact transformer-based audio-visual generation repository for speech-driven synchronized mouth-region synthesis. The workflow takes speech audio and a reference mouth image, builds log-Mel features, conditions on visual identity, fuses audio and visual features, generates a `29 x 96 x 96 x 3` mouth-frame sequence, and produces reconstruction, synchronization, temporal, ablation, and cross-dataset analysis artifacts.

The repository is self-contained and runnable without external downloads. The included demo uses deterministic synthetic samples that mirror the expected research workflow for MIRACL-VC1, LRW, and CREMA-D while keeping execution practical on CPU.

## Repository Structure

- `src/avsyncformer/` contains configuration loading, deterministic seeding, synthetic data generation, preprocessing, model definition, losses, training, evaluation, visualization, and I/O helpers.
- `scripts/` contains the end-to-end workflow entry points for repository initialization, demo data creation, training, evaluation, visualization generation, artifact packaging, and validation.
- `configs/` contains the default research-style configuration and a smaller runnable demo configuration.
- `data/processed/` stores deterministic NPZ, HDF5, and SQLite demo datasets.
- `artifacts/` stores checkpoints, arrays, databases, CSV summaries, figures, and logs created by the workflow.
- `docs/` contains the repository overview and reproducibility notes.
- `tests/` contains repository, data, model, metric, and visualization checks.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Demo Workflow

```bash
python scripts/initialize_repository.py
python scripts/build_demo_data.py
python scripts/create_artifacts.py
python scripts/train_demo_model.py
python scripts/evaluate_demo_model.py
python scripts/make_all_visuals.py
python scripts/validate_repository.py
pytest
```

## Generated Artifacts

The workflow writes deterministic outputs to:

- `artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt`
- `artifacts/checkpoints/keras_h5/small_avsyncformer_compatibility.h5`
- `artifacts/databases/avsyncformer_results.sqlite`
- `artifacts/results/model_scores.csv`
- `artifacts/results/reconstruction_scores.csv`
- `artifacts/results/synchronization_scores.csv`
- `artifacts/results/temporal_scores.csv`
- `artifacts/results/ablation_scores.csv`
- `artifacts/results/cross_dataset_scores.csv`
- `artifacts/figures/architecture_overview.png`
- `artifacts/figures/preprocessing_pipeline.png`
- `artifacts/figures/generated_mouth_sequence_panel.png`

## Model Architecture

Small AVSyncFormer combines:

- A log-Mel audio pathway with an `AudioEncoder` built from Conv1d layers and linear projection.
- A reference mouth pathway with a `VisualEncoder` built from Conv2d layers, adaptive pooling, and projection.
- An `AudioVisualFusion` stage that concatenates audio tokens with the repeated identity token.
- A sinusoidal positional encoding stage for temporal ordering.
- A `TransformerTemporalGenerator` with four encoder blocks, eight attention heads, and feed-forward dimension `1024`.
- A `FrameDecoder` that maps temporal embeddings to `96x96` RGB mouth crops with output values in `[0, 1]`.
- Synchronization heads used for contrastive alignment between generated visual motion and speech features.

## Data Format

Processed NPZ files contain:

- `audio`
- `reference`
- `target`
- `negative_audio`
- `dataset_name`
- `split_name`
- `sample_id`

Processed HDF5 files contain:

- `audio/aligned_log_mel`
- `audio/negative_shifted_log_mel`
- `visual/reference_mouth`
- `visual/target_sequence`
- `metadata/sample_id`
- `metadata/dataset_name`

The primary tensor shapes are:

- Audio: `29 x 80`
- Reference mouth: `96 x 96 x 3`
- Target mouth sequence: `29 x 96 x 96 x 3`
- Negative shifted audio: `4 x 29 x 80`

## Training And Evaluation

`python scripts/train_demo_model.py` runs a two-epoch CPU demo using `configs/demo.yaml`. The script creates a PyTorch checkpoint, training history, and generated prediction outputs. `python scripts/evaluate_demo_model.py` loads the checkpoint, computes demo metrics, writes CSV summaries, and updates the SQLite result database with benchmark-style comparison tables.

## Visualization

`python scripts/make_all_visuals.py` renders the complete visual package from the stored CSV, NPY, HDF5, and SQLite artifacts. The output set includes architecture and preprocessing diagrams, generated mouth panels, reconstruction and synchronization comparisons, temporal curves, ablation summaries, and cross-dataset views.

## Reproducibility Note

The repository uses explicit YAML configuration, deterministic synthetic data generation, and shared seed control for Python, NumPy, and PyTorch. Re-running the workflow regenerates the same processed samples, checkpoints, metrics, and visualization assets for the demo path.

## Citation Note

If you use this repository in research or derived work, please cite the related AVSyncFormer paper and any dataset sources that inform your experimental setup.


