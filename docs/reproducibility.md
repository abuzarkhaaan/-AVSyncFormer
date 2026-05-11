# Reproducibility

## Seed Control

`set_global_seed` synchronizes Python random state, NumPy, and PyTorch so the demo workflow is deterministic across repository runs on CPU.

## Synthetic Demo Data

The repository does not require external dataset downloads for the demo path. Synthetic waveform and mouth-sequence generation use deterministic sample identifiers, stable identity shifts, and smooth sinusoidal mouth-opening curves so the outputs are repeatable and visually consistent.

## Processed NPZ Files

`scripts/build_demo_data.py` writes processed NPZ files for MIRACL-VC1, LRW, and CREMA-D. Each NPZ bundle stores aligned audio features, reference mouth crops, target frame sequences, negative shifted audio, dataset labels, split labels, and sample identifiers.

## HDF5 Files

The processed HDF5 files mirror the NPZ bundles in a grouped format, and the artifact HDF5 files store generated predictions, target sequences, reference mouths, aligned audio, and metric summaries for downstream inspection.

## SQLite Result Database

The repository creates two SQLite databases. The processed data index records per-sample storage metadata, and the result database stores experiments, metrics, ablations, and cross-dataset summaries in structured relational form.

## PyTorch Checkpoint

`artifacts/checkpoints/pytorch/small_avsyncformer_demo.pt` contains `model_state_dict`, `config`, `epoch`, and `metrics`. This checkpoint is sufficient to reload the demo model and regenerate evaluation outputs.

## Compatibility H5 File

`artifacts/checkpoints/keras_h5/small_avsyncformer_compatibility.h5` stores configuration metadata, metrics, and serialized weight arrays in a portable grouped format that is easy to inspect with HDF5 tooling.

## CSV Metric Files

The evaluation workflow writes deterministic CSV summaries for overall scores, reconstruction quality, synchronization behavior, temporal behavior, ablation behavior, and cross-dataset generalization. These files are intended for direct plotting and lightweight repository review.

## Visualization Outputs

`scripts/make_all_visuals.py` builds the complete figure set from the stored CSV, NPY, HDF5, and SQLite artifacts. Because the inputs are deterministic, rerunning the visualization script recreates the same architecture views, metric comparisons, temporal curves, ablation panels, and cross-dataset visuals.
