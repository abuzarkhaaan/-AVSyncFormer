from __future__ import annotations

from pathlib import Path

import torch

from avsyncformer.config import load_config
from avsyncformer.model import AudioEncoder, AudioVisualFusion, FrameDecoder, SinusoidalPositionalEncoding, SmallAVSyncFormer, SyncAudioEncoder, SyncVisualEncoder, TransformerTemporalGenerator, VisualEncoder
from avsyncformer.synthetic_data import build_demo_bundle


def test_component_shapes() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs/demo.yaml")
    audio = torch.rand(2, 29, 80)
    reference = torch.rand(2, 3, 96, 96)
    audio_encoder = AudioEncoder(config.mel_bins, config.embedding_dim)
    visual_encoder = VisualEncoder(config.embedding_dim)
    fusion = AudioVisualFusion(config.embedding_dim)
    positional = SinusoidalPositionalEncoding(config.embedding_dim, config.frames_per_sample)
    temporal = TransformerTemporalGenerator(config.embedding_dim, config.transformer_layers, config.attention_heads, config.ffn_dim, config.dropout)
    decoder = FrameDecoder(config.embedding_dim)
    audio_tokens = audio_encoder(audio)
    visual_token = visual_encoder(reference)
    fused = fusion(audio_tokens, visual_token)
    temporal_tokens = temporal(positional(fused))
    frames = decoder(temporal_tokens)
    assert audio_tokens.shape == (2, 29, 256)
    assert visual_token.shape == (2, 256)
    assert fused.shape == (2, 29, 256)
    assert temporal_tokens.shape == (2, 29, 256)
    assert frames.shape == (2, 29, 3, 96, 96)


def test_small_avsyncformer_forward_outputs() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs/demo.yaml")
    bundle = build_demo_bundle(config)
    model = SmallAVSyncFormer(config)
    audio = torch.from_numpy(bundle["train"]["audio_features"][:2])
    reference = torch.from_numpy(bundle["train"]["reference_images"][:2])
    negative_audio = torch.from_numpy(bundle["train"]["negative_audio"][:2])
    outputs = model(audio, reference, negative_audio=negative_audio)
    assert outputs["generated_frames"].shape == (2, 29, 3, 96, 96)
    assert outputs["sync_audio_embedding"].shape == (2, 128)
    assert outputs["sync_visual_embedding"].shape == (2, 128)
    assert outputs["negative_sync_audio_embeddings"].shape == (2, 4, 128)
    assert outputs["generated_frames"].min().item() >= 0.0
    assert outputs["generated_frames"].max().item() <= 1.0


def test_sync_encoders_output_shapes() -> None:
    audio_encoder = SyncAudioEncoder(80)
    visual_encoder = SyncVisualEncoder()
    audio = torch.rand(3, 29, 80)
    frames = torch.rand(3, 29, 3, 96, 96)
    assert audio_encoder(audio).shape == (3, 128)
    assert visual_encoder(frames).shape == (3, 128)
