# OneStepHidden

OneStepHidden 是一种免训练的一步文本生成图像方法。该实现通过 soft radial phase fusion，将参考图结构注入初始 latent 和 SDXL-Turbo UNet mid-block。

> 论文链接与引用信息将在确定后补充。英文主页见 [README.md](README.md)。

## 方法概述

代码保留当前噪声或特征频谱的幅度，并将其相位与预处理参考图的相位融合。它不会把参考图直接送入 UNet，不捕获参考图的 mid-block feature，不新增训练或优化器，也不执行多步 I2I 采样。

频率半径定义为：

```text
r_f = sqrt(fx^2 + fy^2)
```

soft radial noise weight 定义为：

```text
R_in  = R - delta_R / 2
R_out = R + delta_R / 2
b_R   = clip((r_f - R_in) / (R_out - R_in), 0, 1) ** gamma
```

当默认相位强度 `alpha=1` 时：

```text
p_mix = (1 - b_R) * p_ref + b_R * p_noise
```

`b_R` 越小，参考相位越强；`b_R` 越大，噪声或当前特征相位越强。默认参数为 `R=0.24`、`delta_R=0.02`、`gamma=1.0`、`phase_alpha=1.0`、`midblock_alpha=1.0`。

## 环境要求

- Python 3.10 或更高版本
- 强烈建议使用 NVIDIA CUDA GPU 运行 SDXL-Turbo
- 足够的磁盘空间缓存 SDXL-Turbo 权重

先按照 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)安装与 CUDA 匹配的 PyTorch，再安装其余依赖：

```bash
python -m pip install -r requirements.txt
```

第一次在线运行会从 `stabilityai/sdxl-turbo` 下载模型。代码默认请求 revision `71153311d3dbb46851df1931d3ca6e939de83304`，与当前项目使用的服务器快照一致。

## 快速运行

把参考图放入 `inputs/`，然后运行：

```bash
python run.py \
  --input-image inputs/16.jpg \
  --prompt "a grassy mountain landscape, blue sky, realistic"
```

支持 PNG、JPEG、WebP 和 BMP。若 `--input-image` 指向目录，程序按文件名排序选择第一张支持的图片。默认输出到 `outputs/output.png`，再次运行会覆盖同名文件。

查看全部参数：

```bash
python run.py --help
```

完整参数示例：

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

## 使用服务器已有模型

若服务器已经有 Diffusers 格式的模型快照，可直接指定本地目录，并禁止联网下载：

```bash
python run.py \
  --model-path /path/to/sdxl-turbo/snapshot \
  --local-files-only \
  --input-image inputs/16.jpg \
  --prompt "a grassy mountain landscape, blue sky, realistic"
```

可以用 `HF_HOME` 环境变量指定 Hugging Face 缓存目录。在 AutoDL 上，如果未设置 `HF_HOME` 且 `/root/autodl-tmp/huggingface` 存在，代码会自动使用该目录。

## 关键参数

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--radius` | `0.24` | 中心截止半径 `R` |
| `--transition-width` | `0.02` | 软过渡带宽 `delta_R` |
| `--gamma` | `1.0` | 径向衰减指数 |
| `--phase-alpha` | `1.0` | 初始 latent 相位融合强度 |
| `--midblock-alpha` | `1.0` | mid-block 相位注入强度 |
| `--disable-midblock-injection` | 关闭 | 禁用 mid-block hook |
| `--model-path` | `stabilityai/sdxl-turbo` | 模型 ID 或本地 Diffusers 目录 |
| `--local-files-only` | 关闭 | 禁止下载模型 |

## 测试

以下测试只检查预处理与相位融合核心，不下载模型：

```bash
python -m unittest discover -s tests -v
```

## 引用

请引用配套论文。论文元数据确定后，将补充 BibTeX 和 `CITATION.cff`。

## 致谢

本实现使用 [PyTorch](https://pytorch.org/)、[Hugging Face Diffusers](https://github.com/huggingface/diffusers) 和 [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo)。模型权重仍受其自身许可证和使用条款约束。
