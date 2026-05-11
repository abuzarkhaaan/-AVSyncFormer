from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from avsyncformer.config import AVSyncFormerConfig


class AudioEncoder(nn.Module):
    def __init__(self, mel_bins: int, embedding_dim: int) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(mel_bins, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(128, 192, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(192, 256, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.projection = nn.Sequential(
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        encoded = self.convolutions(audio_features.transpose(1, 2)).transpose(1, 2)
        return self.projection(encoded)


class VisualEncoder(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, reference_image: torch.Tensor) -> torch.Tensor:
        return self.projection(self.features(reference_image))


class AudioVisualFusion(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, audio_tokens: torch.Tensor, visual_token: torch.Tensor) -> torch.Tensor:
        repeated_visual = visual_token.unsqueeze(1).expand(-1, audio_tokens.shape[1], -1)
        return self.projection(torch.cat([audio_tokens, repeated_visual], dim=-1))


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, max_length: int) -> None:
        super().__init__()
        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embedding_dim))
        encoding = torch.zeros(max_length, embedding_dim, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(positions * div_term)
        encoding[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.encoding[:, : tokens.shape[1], :]


class TransformerTemporalGenerator(nn.Module):
    def __init__(self, embedding_dim: int, layers: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, fused_tokens: torch.Tensor) -> torch.Tensor:
        return self.output_norm(self.transformer(fused_tokens))


class FrameDecoder(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(embedding_dim, 128 * 6 * 6)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 96, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(96, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, temporal_tokens: torch.Tensor) -> torch.Tensor:
        batch_size, frames, _ = temporal_tokens.shape
        projected = self.projection(temporal_tokens).reshape(batch_size * frames, 128, 6, 6)
        decoded = self.decoder(projected)
        return decoded.reshape(batch_size, frames, 3, 96, 96)


class SyncAudioEncoder(nn.Module):
    def __init__(self, mel_bins: int, output_dim: int = 128) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(mel_bins, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.projection = nn.Linear(128, output_dim)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        encoded = self.convolutions(audio_features.transpose(1, 2)).mean(dim=-1)
        return F.normalize(self.projection(encoded), dim=-1)


class SyncVisualEncoder(nn.Module):
    def __init__(self, output_dim: int = 128) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Linear(96, output_dim)

    def forward(self, frame_sequence: torch.Tensor) -> torch.Tensor:
        batch_size, frames, channels, height, width = frame_sequence.shape
        flattened = frame_sequence.reshape(batch_size * frames, channels, height, width)
        encoded = self.convolutions(flattened).reshape(batch_size, frames, 96)
        pooled = encoded.mean(dim=1)
        return F.normalize(self.projection(pooled), dim=-1)


class SmallAVSyncFormer(nn.Module):
    def __init__(self, config: AVSyncFormerConfig) -> None:
        super().__init__()
        self.config = config
        self.audio_encoder = AudioEncoder(config.mel_bins, config.embedding_dim)
        self.visual_encoder = VisualEncoder(config.embedding_dim)
        self.fusion = AudioVisualFusion(config.embedding_dim)
        self.positional_encoding = SinusoidalPositionalEncoding(config.embedding_dim, config.frames_per_sample)
        self.temporal_generator = TransformerTemporalGenerator(
            embedding_dim=config.embedding_dim,
            layers=config.transformer_layers,
            heads=config.attention_heads,
            ffn_dim=config.ffn_dim,
            dropout=config.dropout,
        )
        self.frame_decoder = FrameDecoder(config.embedding_dim)
        self.sync_audio_encoder = SyncAudioEncoder(config.mel_bins)
        self.sync_visual_encoder = SyncVisualEncoder()

    def forward(
        self,
        audio_features: torch.Tensor,
        reference_image: torch.Tensor,
        negative_audio: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        audio_tokens = self.audio_encoder(audio_features)
        visual_token = self.visual_encoder(reference_image)
        fused_tokens = self.fusion(audio_tokens, visual_token)
        temporal_tokens = self.temporal_generator(self.positional_encoding(fused_tokens))
        generated_frames = self.frame_decoder(temporal_tokens)
        outputs = {
            "generated_frames": generated_frames,
            "audio_tokens": audio_tokens,
            "visual_token": visual_token,
            "fused_tokens": fused_tokens,
            "temporal_tokens": temporal_tokens,
            "sync_audio_embedding": self.sync_audio_encoder(audio_features),
            "sync_visual_embedding": self.sync_visual_encoder(generated_frames),
        }
        if negative_audio is not None:
            batch_size, negative_count, frame_count, mel_bins = negative_audio.shape
            flattened = negative_audio.reshape(batch_size * negative_count, frame_count, mel_bins)
            encoded = self.sync_audio_encoder(flattened).reshape(batch_size, negative_count, -1)
            outputs["negative_sync_audio_embeddings"] = encoded
        return outputs
