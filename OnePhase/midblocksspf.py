from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .sspf import mix_phase_angles, soft_radial_noise_weight, validate_soft_phase_params


def register_midblock_phase_injection(
    pipe: Any,
    reference_latents: torch.Tensor,
    alpha: float = 1.0,
    R: float = 0.24,
    delta_R: float = 0.06,
    gamma: float = 1.0,
) -> Any:
    """Register a single modifying hook on SDXL-Turbo UNet mid_block."""
    injector = MidBlockPhaseInjector(
        reference_latents=reference_latents,
        alpha=alpha,
        R=R,
        delta_R=delta_R,
        gamma=gamma,
    )
    return pipe.unet.mid_block.register_forward_hook(injector)


class MidBlockPhaseInjector:
    def __init__(self, reference_latents: torch.Tensor, alpha: float, R: float, delta_R: float, gamma: float) -> None:
        if reference_latents.ndim != 4:
            raise ValueError(f"expected reference_latents [B, C, H, W], got {tuple(reference_latents.shape)}")
        validate_soft_phase_params(R=R, delta_R=delta_R, gamma=gamma, alpha=alpha)

        self.structure_map = reference_latents.detach().float().mean(dim=1, keepdim=True)
        self.alpha = float(alpha)
        self.R = float(R)
        self.delta_R = float(delta_R)
        self.gamma = float(gamma)

    def __call__(self, _module: Any, _inputs: Any, output: Any) -> Any:
        feature = extract_main_tensor(output)
        if feature is None or feature.ndim != 4:
            return output

        injected = inject_reference_phase_into_feature(
            feature=feature,
            reference_structure=self.structure_map,
            alpha=self.alpha,
            R=self.R,
            delta_R=self.delta_R,
            gamma=self.gamma,
        )
        return replace_main_tensor(output, injected)


def inject_reference_phase_into_feature(
    feature: torch.Tensor,
    reference_structure: torch.Tensor,
    alpha: float,
    R: float,
    delta_R: float,
    gamma: float,
) -> torch.Tensor:
    validate_soft_phase_params(R=R, delta_R=delta_R, gamma=gamma, alpha=alpha)
    original_dtype = feature.dtype
    height, width = int(feature.shape[-2]), int(feature.shape[-1])

    reference = reference_structure.to(device=feature.device, dtype=torch.float32)
    if tuple(reference.shape[-2:]) != (height, width):
        reference = F.interpolate(reference, size=(height, width), mode="bilinear", align_corners=False)

    feature_float = feature.float()
    feature_fft = torch.fft.fft2(feature_float, dim=(-2, -1))
    reference_fft = torch.fft.fft2(reference, dim=(-2, -1))

    feature_magnitude = feature_fft.abs()
    p_noise = torch.angle(feature_fft)
    p_ref = torch.angle(reference_fft)
    b = soft_radial_noise_weight(
        height=height,
        width=width,
        R=R,
        delta_R=delta_R,
        gamma=gamma,
        device=feature.device,
        dtype=feature_float.dtype,
    )
    p_mix = mix_phase_angles(p_noise=p_noise, p_ref=p_ref, noise_weight=b, alpha=alpha)

    injected_fft = feature_magnitude * torch.exp(1j * p_mix)
    injected = torch.fft.ifft2(injected_fft, dim=(-2, -1)).real
    return injected.to(dtype=original_dtype)


def extract_main_tensor(output: Any) -> torch.Tensor | None:
    if torch.is_tensor(output):
        return output

    sample = getattr(output, "sample", None)
    if torch.is_tensor(sample):
        return sample

    if isinstance(output, (tuple, list)):
        for item in output:
            tensor = extract_main_tensor(item)
            if tensor is not None:
                return tensor

    if isinstance(output, dict):
        for value in output.values():
            tensor = extract_main_tensor(value)
            if tensor is not None:
                return tensor

    return None


def replace_main_tensor(output: Any, new_tensor: torch.Tensor) -> Any:
    if torch.is_tensor(output):
        return new_tensor

    sample = getattr(output, "sample", None)
    if torch.is_tensor(sample):
        output.sample = new_tensor
        return output

    replaced = False

    def replace_once(value: Any) -> Any:
        nonlocal replaced
        if torch.is_tensor(value):
            if not replaced:
                replaced = True
                return new_tensor
            return value
        if isinstance(value, tuple):
            return tuple(replace_once(item) for item in value)
        if isinstance(value, list):
            return [replace_once(item) for item in value]
        if isinstance(value, dict):
            return {key: replace_once(item) for key, item in value.items()}
        return value

    return replace_once(output)
