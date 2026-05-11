# Small AVSyncFormer Repository Overview

## Audio Feature Extraction

The preprocessing pipeline converts deterministic synthetic speech waveforms into stable log-Mel features using the configured sample rate, window length, hop length, and Mel bin count. Audio features are aligned to the `29` video-frame timeline expected by the model.

## Reference Mouth Conditioning

Each synthetic sample includes a deterministic reference mouth crop that encodes visual identity. This crop is reused across the generated frame sequence so the model can separate identity cues from speech-driven motion.

## Audio Encoder

The `AudioEncoder` consumes tensors with shape `batch x 29 x 80`. It applies three Conv1d stages and a linear projection to produce `256`-dimensional temporal tokens for each aligned time step.

## Visual Encoder

The `VisualEncoder` consumes tensors with shape `batch x 3 x 96 x 96`. It uses four Conv2d stages, adaptive average pooling, and a linear projection to create a compact identity embedding.

## Audio-Visual Fusion

The `AudioVisualFusion` module repeats the visual identity embedding across time, concatenates it with the audio tokens, and projects the fused representation back to the shared `256`-dimensional space.

## Transformer Temporal Generator

The `TransformerTemporalGenerator` applies sinusoidal positional encoding followed by four transformer encoder layers with eight attention heads, feed-forward dimension `1024`, and dropout `0.10`. This stage models temporal speech-to-motion structure across the full generated clip.

## Frame Decoder

The `FrameDecoder` maps each temporal embedding to a `96x96` RGB frame through a progressive transposed-convolution stack. The final sigmoid output keeps generated values in the `[0, 1]` range.

## Synchronization Learning

The model includes synchronization encoders for audio and generated visual sequences. Training combines reconstruction, structural similarity style, temporal smoothness, motion consistency, contrastive synchronization, and parameter regularization losses so the demo can reproduce the intended repository workflow.

## Evaluation Outputs

Evaluation writes CSV summaries for overall model comparison, reconstruction quality, synchronization quality, temporal behavior, ablation behavior, and cross-dataset results. A SQLite database mirrors the major result tables for programmatic inspection.

## Generated Artifacts

The repository produces processed NPZ and HDF5 datasets, a processed SQLite sample index, a PyTorch checkpoint, a compatibility H5 file, result CSVs, visualization PNG files, NPY arrays, and a final validation summary. Together these outputs make the repository easy to rerun, inspect, and publish.
