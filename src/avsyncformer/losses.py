from __future__ import annotations

import torch
import torch.nn.functional as F


def reconstruction_l1_loss(predicted_frames: torch.Tensor, target_frames: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(predicted_frames, target_frames)


def ssim_style_loss(predicted_frames: torch.Tensor, target_frames: torch.Tensor) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_pred = predicted_frames.mean(dim=(-1, -2), keepdim=True)
    mu_target = target_frames.mean(dim=(-1, -2), keepdim=True)
    sigma_pred = ((predicted_frames - mu_pred) ** 2).mean(dim=(-1, -2), keepdim=True)
    sigma_target = ((target_frames - mu_target) ** 2).mean(dim=(-1, -2), keepdim=True)
    sigma_cross = ((predicted_frames - mu_pred) * (target_frames - mu_target)).mean(dim=(-1, -2), keepdim=True)
    numerator = (2.0 * mu_pred * mu_target + c1) * (2.0 * sigma_cross + c2)
    denominator = (mu_pred.pow(2) + mu_target.pow(2) + c1) * (sigma_pred + sigma_target + c2)
    similarity = numerator / denominator.clamp_min(1e-6)
    return 1.0 - similarity.mean()


def temporal_smoothness_loss(predicted_frames: torch.Tensor, target_frames: torch.Tensor) -> torch.Tensor:
    predicted_delta = predicted_frames[:, 1:] - predicted_frames[:, :-1]
    target_delta = target_frames[:, 1:] - target_frames[:, :-1]
    return F.l1_loss(predicted_delta, target_delta)


def _mouth_signal(sequence: torch.Tensor) -> torch.Tensor:
    center_patch = sequence[:, :, :, 38:74, 18:78]
    return 1.0 - center_patch.mean(dim=(2, 3, 4))


def motion_consistency_loss(predicted_frames: torch.Tensor, target_frames: torch.Tensor) -> torch.Tensor:
    predicted_motion = _mouth_signal(predicted_frames)[:, 1:] - _mouth_signal(predicted_frames)[:, :-1]
    target_motion = _mouth_signal(target_frames)[:, 1:] - _mouth_signal(target_frames)[:, :-1]
    return F.mse_loss(predicted_motion, target_motion)


def contrastive_sync_loss(
    sync_audio_embedding: torch.Tensor,
    sync_visual_embedding: torch.Tensor,
    negative_sync_audio_embeddings: torch.Tensor,
) -> torch.Tensor:
    positive_similarity = F.cosine_similarity(sync_audio_embedding, sync_visual_embedding, dim=-1)
    negative_similarity = F.cosine_similarity(
        negative_sync_audio_embeddings,
        sync_visual_embedding.unsqueeze(1).expand_as(negative_sync_audio_embeddings),
        dim=-1,
    )
    margin = 0.2
    losses = F.relu(margin - positive_similarity.unsqueeze(1) + negative_similarity)
    return losses.mean()


def regularization_loss(temporal_tokens: torch.Tensor) -> torch.Tensor:
    return temporal_tokens.pow(2).mean()


def total_avsyncformer_loss(
    outputs: dict[str, torch.Tensor],
    target_frames: torch.Tensor,
    config,
    negative_sync_audio_embeddings: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | float]:
    predicted_frames = outputs["generated_frames"]
    negative_embeddings = outputs.get("negative_sync_audio_embeddings", negative_sync_audio_embeddings)
    if negative_embeddings is None:
        raise ValueError("Negative audio embeddings are required for synchronization loss")
    reconstruction = reconstruction_l1_loss(predicted_frames, target_frames)
    ssim_value = ssim_style_loss(predicted_frames, target_frames)
    synchronization = contrastive_sync_loss(outputs["sync_audio_embedding"], outputs["sync_visual_embedding"], negative_embeddings)
    temporal = temporal_smoothness_loss(predicted_frames, target_frames)
    motion = motion_consistency_loss(predicted_frames, target_frames)
    regularization = regularization_loss(outputs["temporal_tokens"])
    total = (
        config.lambda_rec * reconstruction
        + config.lambda_ssim * ssim_value
        + config.lambda_sync * synchronization
        + config.lambda_temp * temporal
        + config.lambda_motion * motion
        + config.lambda_reg * regularization
    )
    return {
        "total": total,
        "reconstruction_l1_loss": float(reconstruction.detach().cpu().item()),
        "ssim_style_loss": float(ssim_value.detach().cpu().item()),
        "contrastive_sync_loss": float(synchronization.detach().cpu().item()),
        "temporal_smoothness_loss": float(temporal.detach().cpu().item()),
        "motion_consistency_loss": float(motion.detach().cpu().item()),
        "regularization_loss": float(regularization.detach().cpu().item()),
    }
