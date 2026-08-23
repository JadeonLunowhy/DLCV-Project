<div align="center">
  <h1>OneStepHidden</h1>
  <p><strong>Training-free, one-step hidden-image generation via soft spectral phase fusion</strong></p>
</div>

<p align="center">
  <img src="assets/results/snow_village.png" width="19%" alt="OneStepHidden result: snowy village" />
  <img src="assets/results/golden_hills.png" width="19%" alt="OneStepHidden result: golden hills" />
  <img src="assets/results/ocean_waves.png" width="19%" alt="OneStepHidden result: ocean waves" />
  <img src="assets/results/tropical_islands.png" width="19%" alt="OneStepHidden result: tropical islands" />
  <img src="assets/results/aurora.png" width="19%" alt="OneStepHidden result: aurora" />
</p>

<p align="center"><em>One reference structure, diverse scenes generated in a single denoising step.</em></p>

Official implementation of **OneStepHidden**, a plug-and-play method that embeds reference structure into text-guided generation with SDXL-Turbo.

> Paper link and citation will be added when available.

## Method Overview

<p align="center">
  <img src="assets/method_overview.png" width="100%" alt="OneStepHidden method overview" />
</p>

OneStepHidden takes a reference image and a text prompt as input. The reference image is preprocessed and encoded into the latent space, where the proposed **Soft Spectral Phase Fusion (SSPF)** module transfers its structural phase information into random noise while retaining the noise magnitude. The fused latent is then passed to SDXL-Turbo for one-step text-guided generation.

To reinforce the hidden structure during denoising, SSPF is also applied to the UNet mid-block feature. The entire process is training-free and requires no model fine-tuning, optimization, reference-feature trajectory, or multi-step image-to-image sampling.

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
  --input-image inputs/reference.jpg \
  --prompt "a grassy mountain landscape, blue sky, realistic"
```

Supported reference formats are PNG, JPEG, WebP, and BMP. If `--input-image` points to a directory, the script selects the first supported image in filename order. The result is written to `outputs/output.png` by default and an existing file at that path is overwritten.

Run `python run.py --help` for all available options. A typical parameterized run is:

```bash
python run.py \
  --input-image inputs/reference.jpg \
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
  --input-image inputs/reference.jpg \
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
├── assets/                  # README figures and generated examples
├── inputs/                  # reference images
├── outputs/                 # generated files; ignored by Git
├── utils/image_preprocess.py
├── utils/midblocksspf.py
├── utils/model_utils.py
├── utils/sspf.py
├── requirements.txt
└── run.py
```

## Citation

Please cite the accompanying paper. The BibTeX entry and `CITATION.cff` will be added after the paper metadata is finalized.

## Acknowledgements

This implementation uses [PyTorch](https://pytorch.org/), [Hugging Face Diffusers](https://github.com/huggingface/diffusers), and [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo). Use of the model weights remains subject to their own license and terms.
