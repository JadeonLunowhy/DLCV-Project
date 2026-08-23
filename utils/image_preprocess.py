from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def preprocess_reference(
    image_path: str | Path,
    width: int,
    height: int,
    lowfreq: float = 0.2,
) -> Image.Image:
    """Create the R3-style soft low-frequency reference map used by this project."""
    if not 0.0 < lowfreq < 1.0:
        raise ValueError("lowfreq must be in (0, 1)")

    image = load_rgb_image(image_path, width=width, height=height)
    gray = rgb_to_grayscale_01(image)
    gray = normalize_to_01(gray)
    lowpassed = soft_lowpass(gray, ratio=lowfreq)
    processed = normalize_to_01(lowpassed)
    return gray_to_rgb_image(processed)


def load_rgb_image(image_path: str | Path, width: int, height: int) -> Image.Image:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"reference image does not exist: {path}")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    resample = getattr(Image, "Resampling", Image).LANCZOS
    image = Image.open(path).convert("RGB")
    return image.resize((width, height), resample=resample)


def rgb_to_grayscale_01(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(gray, 0.0, 1.0).astype(np.float32)


def normalize_to_01(values: np.ndarray, percentile_clip: bool = True) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

    if percentile_clip:
        lo, hi = np.percentile(array, [1.0, 99.0])
        if float(hi - lo) > 1e-8:
            array = np.clip(array, lo, hi)

    min_value = float(np.min(array))
    max_value = float(np.max(array))
    if max_value - min_value <= 1e-8:
        return np.zeros_like(array, dtype=np.float32)

    normalized = (array - min_value) / (max_value - min_value)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def soft_lowpass(values: np.ndarray, ratio: float) -> np.ndarray:
    if values.ndim != 2:
        raise ValueError("soft_lowpass expects a single-channel [H, W] array")

    height, width = values.shape
    yy, xx = np.ogrid[:height, :width]
    center_y = height // 2
    center_x = width // 2
    radius = np.sqrt((yy - center_y) ** 2 + (xx - center_x) ** 2)
    max_radius = min(height, width) / 2.0
    cutoff = ratio * max_radius
    transition_width = 0.03 * max_radius
    inner = max(cutoff - transition_width, 0.0)
    outer = cutoff + transition_width

    mask = np.zeros((height, width), dtype=np.float32)
    mask[radius <= inner] = 1.0
    transition = (radius > inner) & (radius < outer)
    t = (radius[transition] - inner) / max(outer - inner, 1e-8)
    mask[transition] = 0.5 * (1.0 + np.cos(np.pi * t))

    spectrum = np.fft.fftshift(np.fft.fft2(values))
    filtered = spectrum * mask
    lowpassed = np.fft.ifft2(np.fft.ifftshift(filtered)).real
    return lowpassed.astype(np.float32)


def gray_to_rgb_image(values: np.ndarray) -> Image.Image:
    uint8 = (np.clip(values, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(uint8, mode="L").convert("RGB")
