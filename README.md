# OneStepHidden

Official implementation of **OneStepHidden**, a training-free, one-step text-to-image method that injects reference structure through soft radial phase fusion in the initial latent and the SDXL-Turbo UNet mid-block.

> Paper link and citation will be added when available. A Chinese guide is available in [README_zh-CN.md](README_zh-CN.md).

## Method overview

The code keeps the magnitude of the current noise or feature spectrum and blends its phase with the phase obtained from a preprocessed reference image. It does not feed the reference image into the UNet, capture reference mid-block features, train a model, run an optimizer, or perform multi-step image-to-image sampling.

For frequency radius

```text
r_f = sqrt(fx^2 + fy^2),
```

the soft radial noise weight is

```text
R_in  = R - delta_R / 2
R_out = R + delta_R / 2
b_R   = clip((r_f - R_in) / (R_out - R_in), 0, 1) ** gamma.
```

With the default phase strength `alpha = 1`, the implementation blends phases as

```text
p_mix = (1 - b_R) * p_ref + b_R * p_noise.
```

Smaller `b_R` values retain more reference phase; larger values retain more noise/current-feature phase. The default method parameters are `R=0.24`, `delta_R=0.02`, `gamma=1.0`, `phase_alpha=1.0`, and `midblock_alpha=1.0`.

## Requirements

- Python 3.10 or newer
- An NVIDIA CUDA GPU is strongly recommended for SDXL-Turbo
- Enough disk space to cache the SDXL-Turbo weights

Create an environment and install a PyTorch build matching your CUDA version using the [official PyTorch installer](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The first online run downloads the model from `stabilityai/sdxl-turbo`. By default, the code requests revision `71153311d3dbb46851df1931d3ca6e939de83304`, matching the model snapshot used by this version of the project.

## Quick start

Place a reference image in `inputs/`, then run:

```bash
python run.py \
  --input-image inputs/16.jpg \
  --prompt "a grassy mountain landscape, blue sky, realistic"
```

Supported reference formats are PNG, JPEG, WebP, and BMP. If `--input-image` points to a directory, the script selects the first supported image in filename order. The result is written to `outputs/output.png` by default and an existing file at that path is overwritten.

Run `python run.py --help` for all available options. A typical parameterized run is:

```bash
python run.py \
  --input-image inputs/16.jpg \
  --prompt "a grassy mountain landscape, blue sky, realistic" \
  --seed 42 \
  --radius 0.24 \
  --transition-width 0.02 \
  --gamma 1.0 \
  --phase-alpha 1.0 \
  --midblock-alpha 1.0
```

### Using an existing server-side model snapshot

To avoid downloading weights, point to a local Diffusers model directory and disable network access:

```bash
python run.py \
  --model-path /path/to/sdxl-turbo/snapshot \
  --local-files-only \
  --input-image inputs/16.jpg \
  --prompt "a grassy mountain landscape, blue sky, realistic"
```

The optional `HF_HOME` environment variable controls the Hugging Face cache location. On AutoDL systems, the code also recognizes `/root/autodl-tmp/huggingface` when that directory exists and `HF_HOME` is not already set.

## Key options

| Option | Default | Meaning |
|---|---:|---|
| `--radius` | `0.24` | Center cutoff radius `R` |
| `--transition-width` | `0.02` | Soft transition width `delta_R` |
| `--gamma` | `1.0` | Radial decay exponent |
| `--phase-alpha` | `1.0` | Initial-latent phase-fusion strength |
| `--midblock-alpha` | `1.0` | Mid-block phase-injection strength |
| `--disable-midblock-injection` | off | Disable the mid-block hook |
| `--model-path` | `stabilityai/sdxl-turbo` | Model ID or local Diffusers directory |
| `--local-files-only` | off | Prevent model downloads |

## Repository layout

```text
.
├── inputs/                  # reference images
├── outputs/                 # generated files; ignored by Git
├── tests/test_core.py       # lightweight numerical tests
├── utils/image_preprocess.py
├── utils/midblocksspf.py
├── utils/model_utils.py
├── utils/sspf.py
├── requirements.txt
└── run.py
```

## Tests

The core preprocessing and phase-fusion tests do not download model weights:

```bash
python -m unittest discover -s tests -v
```

## Citation

Please cite the accompanying paper. The BibTeX entry and `CITATION.cff` will be added after the paper metadata is finalized.

## Acknowledgements

This implementation uses [PyTorch](https://pytorch.org/), [Hugging Face Diffusers](https://github.com/huggingface/diffusers), and [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo). Use of the model weights remains subject to their own license and terms.
