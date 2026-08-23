from __future__ import annotations

import math

import torch


def soft_radial_phase_fusion(
    z_noise: torch.Tensor,
    z_ref: torch.Tensor,
    R: float = 0.24,
    delta_R: float = 0.06,
    gamma: float = 1.0,
    alpha: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Fuse reference phase into initial noise latents with a soft radial decay."""
    if z_noise.shape != z_ref.shape:
        raise ValueError(f"z_noise and z_ref must have the same shape: {tuple(z_noise.shape)} != {tuple(z_ref.shape)}")
    if z_noise.ndim != 4:
        raise ValueError(f"expected latents [B, C, H, W], got {tuple(z_noise.shape)}")
    validate_soft_phase_params(R=R, delta_R=delta_R, gamma=gamma, alpha=alpha)

    original_dtype = z_noise.dtype
    noise = z_noise.float()
    reference = z_ref.to(device=z_noise.device, dtype=torch.float32)

    noise_fft = torch.fft.fft2(noise, dim=(-2, -1), norm="ortho")
    ref_fft = torch.fft.fft2(reference, dim=(-2, -1), norm="ortho")

    noise_magnitude = noise_fft.abs()
    p_noise = torch.angle(noise_fft)
    p_ref = torch.angle(ref_fft)
    b = soft_radial_noise_weight(
        height=noise.shape[-2],
        width=noise.shape[-1],
        R=R,
        delta_R=delta_R,
        gamma=gamma,
        device=noise.device,
        dtype=noise.dtype,
    )
    p_mix = mix_phase_angles(p_noise=p_noise, p_ref=p_ref, noise_weight=b, alpha=alpha)

    fused_fft = noise_magnitude * torch.exp(1j * p_mix)
    fused = torch.fft.ifft2(fused_fft, dim=(-2, -1), norm="ortho").real
    fused = match_mean_std(fused, noise, eps=eps)
    return fused.to(dtype=original_dtype)


def soft_radial_noise_weight(
    height: int,
    width: int,
    R: float,
    delta_R: float,
    gamma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    validate_soft_phase_params(R=R, delta_R=delta_R, gamma=gamma, alpha=1.0)
    fy = torch.fft.fftfreq(height, d=1.0, device=device).view(height, 1)
    fx = torch.fft.fftfreq(width, d=1.0, device=device).view(1, width)
    r_f = torch.sqrt(fx.square() + fy.square())

    R_in = R - delta_R / 2.0
    R_out = R + delta_R / 2.0
    b = (r_f - R_in) / max(R_out - R_in, 1e-8)
    b = torch.clamp(b, 0.0, 1.0)
    b = b.pow(gamma)
    return b.to(dtype=dtype).view(1, 1, height, width)


def mix_phase_angles(
    p_noise: torch.Tensor,
    p_ref: torch.Tensor,
    noise_weight: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    reference_weight = (1.0 - noise_weight) * float(alpha)
    effective_noise_weight = 1.0 - reference_weight
    return reference_weight * p_ref + effective_noise_weight * p_noise


def validate_soft_phase_params(R: float, delta_R: float, gamma: float, alpha: float) -> None:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if R < 0.0 or R > math.sqrt(0.5**2 + 0.5**2):
        raise ValueError("R must be in [0, 0.7072]")
    if delta_R <= 0.0:
        raise ValueError("delta_R must be positive")
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")


def match_mean_std(values: torch.Tensor, source: torch.Tensor, eps: float) -> torch.Tensor:
    reduce_dims = tuple(range(1, values.ndim))
    source_mean = source.mean(dim=reduce_dims, keepdim=True)
    source_std = source.std(dim=reduce_dims, keepdim=True, unbiased=False).clamp_min(eps)
    values_mean = values.mean(dim=reduce_dims, keepdim=True)
    values_std = values.std(dim=reduce_dims, keepdim=True, unbiased=False).clamp_min(eps)
    return (values - values_mean) / values_std * source_std + source_mean
