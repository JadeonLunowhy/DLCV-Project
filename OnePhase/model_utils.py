from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers import AutoPipelineForText2Image
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image


def configure_optional_model_cache() -> None:
    if os.environ.get("HF_HOME"):
        return

    autodl_cache = Path("/root/autodl-tmp/huggingface")
    if autodl_cache.is_dir():
        os.environ["HF_HOME"] = str(autodl_cache)
        os.environ["TRANSFORMERS_CACHE"] = str(autodl_cache)
        os.environ["HF_DATASETS_CACHE"] = str(autodl_cache)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config requests cuda, but torch.cuda.is_available() is false")
    return device


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    normalized = dtype_name.lower()
    if normalized == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16 if device.type == "cuda" else torch.float32
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {dtype_name}")


def load_pipeline(
    model_path: str,
    device: torch.device,
    dtype: torch.dtype,
    allow_download: bool,
    revision: str | None = None,
) -> AutoPipelineForText2Image:
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "local_files_only": not allow_download,
    }
    if dtype is torch.float16:
        kwargs["variant"] = "fp16"
    if revision and not Path(model_path).expanduser().is_dir():
        kwargs["revision"] = revision

    try:
        pipe = AutoPipelineForText2Image.from_pretrained(model_path, **kwargs)
    except (OSError, ValueError) as exc:
        message = str(exc).lower()
        if kwargs.get("variant") != "fp16" or ("variant" not in message and "fp16" not in message):
            raise
        kwargs.pop("variant", None)
        pipe = AutoPipelineForText2Image.from_pretrained(model_path, **kwargs)

    pipe.to(device)
    pipe.set_progress_bar_config(disable=False)
    return pipe


def encode_reference_latents(
    pipe: AutoPipelineForText2Image,
    image: Image.Image,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    original_vae_dtype = next(pipe.vae.parameters()).dtype
    vae_dtype = torch.float32 if device.type == "cpu" or getattr(pipe.vae.config, "force_upcast", False) else original_vae_dtype

    if original_vae_dtype != vae_dtype:
        pipe.vae.to(dtype=vae_dtype)

    pixel_values = image_to_vae_tensor(image, device=device, dtype=vae_dtype)
    scaling_factor = float(getattr(pipe.vae.config, "scaling_factor", 0.18215))
    with torch.inference_mode():
        latents = pipe.vae.encode(pixel_values).latent_dist.mean
        latents = latents * scaling_factor

    if original_vae_dtype != vae_dtype:
        pipe.vae.to(dtype=original_vae_dtype)

    return latents.to(device=device, dtype=dtype)


def image_to_vae_tensor(image: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    values = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor * 2.0 - 1.0
    return tensor.to(device=device, dtype=dtype)


def make_initial_noise(
    pipe: AutoPipelineForText2Image,
    width: int,
    height: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    scale_factor = int(getattr(pipe, "vae_scale_factor", 8))
    latent_height = height // scale_factor
    latent_width = width // scale_factor
    latent_channels = int(pipe.unet.config.in_channels)
    shape = (1, latent_channels, latent_height, latent_width)
    generator = torch.Generator(device=device).manual_seed(seed)
    return randn_tensor(shape, generator=generator, device=device, dtype=dtype)


def decode_latents_to_pil(pipe: AutoPipelineForText2Image, latents: torch.Tensor) -> Image.Image:
    device = latents.device
    scaling_factor = float(getattr(pipe.vae.config, "scaling_factor", 0.18215))
    original_vae_dtype = next(pipe.vae.parameters()).dtype
    vae_dtype = torch.float32 if getattr(pipe.vae.config, "force_upcast", False) else original_vae_dtype

    if original_vae_dtype != vae_dtype:
        pipe.vae.to(dtype=vae_dtype)

    with torch.inference_mode():
        decoded = pipe.vae.decode(latents.detach().to(device=device, dtype=vae_dtype) / scaling_factor).sample

    if original_vae_dtype != vae_dtype:
        pipe.vae.to(dtype=original_vae_dtype)

    image = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
    array = (image[0].detach().float().cpu().permute(1, 2, 0) * 255.0).round().to(torch.uint8).numpy()
    return Image.fromarray(array, mode="RGB")


def generate_final_image(
    pipe: AutoPipelineForText2Image,
    latents: torch.Tensor,
    prompt: str,
    negative_prompt: str,
    num_inference_steps: int,
    guidance_scale: float,
    width: int,
    height: int,
) -> Image.Image:
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            latents=latents.clone(),
        )
    return result.images[0]
