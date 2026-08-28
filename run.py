from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from OnePhase.image_preprocess import preprocess_reference
from OnePhase.midblocksspf import register_midblock_phase_injection
from OnePhase.model_utils import (
    configure_optional_model_cache,
    encode_reference_latents,
    generate_final_image,
    load_pipeline,
    make_initial_noise,
    resolve_device,
    resolve_dtype,
    set_seed,
)
from OnePhase.sspf import soft_radial_phase_fusion, validate_soft_phase_params


PROJECT_DIR = Path(__file__).resolve().parent
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_MODEL_ID = "stabilityai/sdxl-turbo"
DEFAULT_MODEL_REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"

# Default prompt. Command-line arguments can override every commonly changed value.
PROMPT = "a grassy mountain landscape, blue sky, realistic"

CONFIG: dict[str, Any] = {
    "input_image": "inputs",
    "prompt": PROMPT,
    "negative_prompt": "",
    "seed": 42,
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 1,
    "guidance_scale": 0.0,
    "model_path": DEFAULT_MODEL_ID,
    "model_revision": DEFAULT_MODEL_REVISION,
    "allow_download": True,
    "device": "cuda",
    "dtype": "fp16",
    "reference_preprocess_lowfreq": 0.2,
    "phase_alpha": 1.0,
    "midblock_alpha": 1.0,
    "use_midblock_injection": True,
    "R": 0.24,
    "delta_R": 0.02,
    "gamma": 1.0,
    "output_path": "outputs/output.png",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Training-free one-step text-to-image generation with soft radial phase fusion."
    )
    parser.add_argument("--input-image", help="Reference image or directory. Defaults to inputs/.")
    parser.add_argument("--prompt", help="Text prompt.")
    parser.add_argument("--negative-prompt", help="Negative text prompt.")
    parser.add_argument("--output-path", help="Output image path.")
    parser.add_argument("--model-path", help="Hugging Face model ID or a local model directory.")
    parser.add_argument("--model-revision", help="Hugging Face revision. Use 'none' for the repository default branch.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"))
    parser.add_argument("--phase-alpha", type=float)
    parser.add_argument("--midblock-alpha", type=float)
    parser.add_argument("--radius", dest="R", type=float, help="Soft radial center cutoff R.")
    parser.add_argument("--transition-width", dest="delta_R", type=float, help="Soft transition width delta_R.")
    parser.add_argument("--gamma", type=float)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Disable model downloads and use only locally cached files.",
    )
    parser.add_argument(
        "--disable-midblock-injection",
        action="store_true",
        help="Disable the UNet mid-block phase-injection hook.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    config = CONFIG.copy()
    for key in (
        "input_image",
        "prompt",
        "negative_prompt",
        "output_path",
        "model_path",
        "seed",
        "width",
        "height",
        "device",
        "dtype",
        "phase_alpha",
        "midblock_alpha",
        "R",
        "delta_R",
        "gamma",
    ):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value

    if args.model_revision is not None:
        revision = args.model_revision.strip()
        config["model_revision"] = None if revision.lower() == "none" else revision
    if args.local_files_only:
        config["allow_download"] = False
    if args.disable_midblock_injection:
        config["use_midblock_injection"] = False
    return config


def main() -> None:
    config = config_from_args(build_parser().parse_args())
    validate_config(config)
    prompt = str(config["prompt"]).strip()

    input_path = resolve_input_image(config, quiet=False)
    output_path = resolve_project_path(str(config["output_path"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    configure_optional_model_cache()
    device = resolve_device(str(config["device"]))
    dtype = resolve_dtype(str(config["dtype"]), device)
    set_seed(int(config["seed"]))

    print("OneStepHidden finalversion settings:")
    print(f"  reference: {input_path}")
    print(f"  model_path: {config['model_path']}")
    print(f"  model_revision: {config['model_revision']}")
    print(f"  device: {device}")
    print(f"  dtype: {dtype}")
    print(f"  prompt: {prompt}")
    print(f"  seed: {config['seed']}")
    print(f"  size: {config['width']}x{config['height']}")
    print(f"  soft phase R/delta_R/gamma: {config['R']}/{config['delta_R']}/{config['gamma']}")
    print(f"  phase alpha / midblock alpha: {config['phase_alpha']} / {config['midblock_alpha']}")

    pipe = load_pipeline(
        str(config["model_path"]),
        device=device,
        dtype=dtype,
        allow_download=bool(config["allow_download"]),
        revision=config.get("model_revision"),
    )

    processed_reference = preprocess_reference(
        input_path,
        width=int(config["width"]),
        height=int(config["height"]),
        lowfreq=float(config["reference_preprocess_lowfreq"]),
    )

    reference_latents = encode_reference_latents(pipe, processed_reference, device=device, dtype=dtype)
    random_latents = make_initial_noise(
        pipe,
        width=int(config["width"]),
        height=int(config["height"]),
        seed=int(config["seed"]),
        device=device,
        dtype=dtype,
    )
    fused_latents = soft_radial_phase_fusion(
        z_noise=random_latents,
        z_ref=reference_latents.to(device=random_latents.device, dtype=random_latents.dtype),
        R=float(config["R"]),
        delta_R=float(config["delta_R"]),
        gamma=float(config["gamma"]),
        alpha=float(config["phase_alpha"]),
    )

    handle = None
    if bool(config["use_midblock_injection"]):
        handle = register_midblock_phase_injection(
            pipe=pipe,
            reference_latents=reference_latents,
            alpha=float(config["midblock_alpha"]),
            R=float(config["R"]),
            delta_R=float(config["delta_R"]),
            gamma=float(config["gamma"]),
        )
    try:
        final_image = generate_final_image(
            pipe=pipe,
            latents=fused_latents,
            prompt=prompt,
            negative_prompt=str(config["negative_prompt"]),
            num_inference_steps=int(config["num_inference_steps"]),
            guidance_scale=float(config["guidance_scale"]),
            width=int(config["width"]),
            height=int(config["height"]),
        )
        final_image.save(output_path)
        print(f"Saved final image: {output_path}")
    finally:
        if handle is not None:
            handle.remove()


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path


def resolve_input_image(config: dict[str, Any], quiet: bool = True) -> Path:
    input_value = str(config.get("input_image", "inputs")).strip()
    inputs_dir = PROJECT_DIR / "inputs"

    if input_value and input_value.lower() != "auto":
        requested_path = resolve_project_path(input_value)
        if requested_path.is_file():
            return requested_path
        if requested_path.is_dir():
            return find_first_image(requested_path)

        fallback = find_first_image(inputs_dir, required=False)
        if fallback is not None:
            if not quiet:
                print(f"  configured input image not found: {requested_path}")
                print(f"  auto-selected input image: {fallback}")
            return fallback

        suffixes = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise FileNotFoundError(
            f"input image does not exist: {requested_path}. "
            f"No supported image found in {inputs_dir}. Supported suffixes: {suffixes}"
        )

    return find_first_image(inputs_dir)


def find_first_image(directory: Path, required: bool = True) -> Path | None:
    images = (
        sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        if directory.is_dir()
        else []
    )

    if images:
        return images[0]
    if not required:
        return None

    suffixes = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
    raise FileNotFoundError(f"No input image found in {directory}. Supported suffixes: {suffixes}")


def validate_config(config: dict[str, Any]) -> None:
    width = int(config["width"])
    height = int(config["height"])
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if width % 8 != 0 or height % 8 != 0:
        raise ValueError("width and height must be divisible by 8")
    if int(config["num_inference_steps"]) <= 0:
        raise ValueError("num_inference_steps must be positive")
    prompt = str(config["prompt"]).strip()
    if not prompt:
        raise ValueError("prompt must be a non-empty string")
    validate_soft_phase_params(
        R=float(config["R"]),
        delta_R=float(config["delta_R"]),
        gamma=float(config["gamma"]),
        alpha=float(config["phase_alpha"]),
    )
    validate_soft_phase_params(
        R=float(config["R"]),
        delta_R=float(config["delta_R"]),
        gamma=float(config["gamma"]),
        alpha=float(config["midblock_alpha"]),
    )
    resolve_input_image(config)


if __name__ == "__main__":
    main()
