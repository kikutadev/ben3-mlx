# BEN3 MLX

English | [日本語](README.ja.md)

[![BEN3 MLX — background removal comparison](docs/assets/gallery-preview.jpg)](https://kikutadev.github.io/ben3-mlx/)

**[Interactive gallery](https://kikutadev.github.io/ben3-mlx/)** · [日本語ギャラリー](https://kikutadev.github.io/ben3-mlx/index-ja.html) · [Benchmarks](https://kikutadev.github.io/ben3-mlx/performance.html) · [Model weights](https://huggingface.co/kikuta/BEN3-MLX)

Native MLX background removal on Apple Silicon, based on the public [BEN3](https://github.com/PramaLLC/BEN3) generator. No PyTorch, Transformers or CUDA required at inference time.

## Features

- FP16 and FP32 native inference with automatic weight download.
- Soft alpha masks and transparent PNGs at original image resolution.
- Bounded-memory image batches and streaming video with lossless alpha.
- Optional multi-hypothesis consensus, edge refinement and foreground color correction.
- Optimized attention, convolution, mask selection and high-resolution output processing.

## Performance

Apple M1 Max (32 GB), 1024 × 1024 model input, batch 1:

| Precision | PyTorch MPS | MLX | Speedup |
|---|---:|---:|---:|
| FP16 | 609.2 ms | 287.3 ms | **2.12×** |
| FP32 | 682.6 ms | 384.2 ms | **1.78×** |

Same weights and normalized inputs, two images, synchronized warm forward timings. MPS CPU fallback disabled. MLX peak allocator memory: 1.59 GB (FP16), 3.19 GB (FP32); low-memory FP16 streaming measured 1.22 GB at batch 1. These are not total process-memory figures. [GPU comparison](benchmarks/mps-current-20261204.json) · [Streaming measurements](benchmarks/video-batch-current-20261204.json).

### Alpha quality

All 500 original-resolution AIM-500 labels, FP16, 1024px model grid:

| Metric | Selected mask | Consensus + refinement |
|---|---:|---:|
| Alpha MAE ↓ | 0.016271 | 0.015367 |
| Partial-alpha MAE ↓ | 0.215260 | 0.166280 |
| Gradient error ↓ | 37.567755 | 21.394941 |
| IoU ↑ | 0.935125 | 0.941634 |

Optional consensus + refinement reduced partial-alpha MAE by **22.75%** and gradient error by **43.05%**. Overall MAE improved on 413 images and worsened on 87. Evaluation uses a pinned AIM-500 mirror, not independently verified against the original archive. [Per-image data](benchmarks/aim-full-20261204.json).

### High-resolution output

| Operation | Before | After |
|---|---:|---:|
| 8K alpha reconstruction | 11.8–13.3 ms | 2.4–3.1 ms |
| 8K edge refinement | 495–504 ms | 180–185 ms |
| 8K RGBA inference with refinement and color correction | 3.44–3.62 s | 1.53–1.57 s |
| 4K lossless video, 8 frames, FFV1 | 6.34 s | 3.87 s |

Each row compares its immediately preceding implementation using resampled source frames; tested outputs matched exactly. These are output-processing gains, not a common-baseline model speedup. [Benchmarks and methodology](https://kikutadev.github.io/ben3-mlx/performance.html) · [Raw measurements](benchmarks/).

## Installation

Apple Silicon Mac, Python 3.10+, macOS supported by MLX 0.30 or later.

```sh
pip install git+https://github.com/kikutadev/ben3-mlx.git
ben3-mlx input.jpg -o output --precision fp16
```

The first run downloads the corresponding [FP16 or FP32 checkpoint](https://huggingface.co/kikuta/BEN3-MLX). To use local weights, pass `--weights path/to/model.safetensors`.

### Python

```python
from PIL import Image
from ben3_mlx import BEN3

model = BEN3(precision="fp16")
model.inference(Image.open("input.jpg")).save("foreground.png")
```

For the gallery settings:

```python
model = BEN3(
    precision="fp16",
    hypothesis_ensemble=True,
    refine_edges=True,
    decontaminate=True,
)
```

The API returns RGBA images. The default inference grid is 1024 × 1024; output alpha is reconstructed at source resolution. Existing source alpha is replaced.

### Options

| Option | Purpose |
|---|---|
| `--precision fp16` | Faster inference; FP32 is the image CLI default |
| `--low-memory` | Reduce peak activation memory |
| `--batch-size 2` | Batch images |
| `--mask` | Also save grayscale alpha masks |
| `--hypothesis-ensemble` | Agreement-gated averaging of native masks |
| `--refine-edges` | Refine alpha boundaries |
| `--decontaminate` | Reduce foreground color halos |
| `--flip-ensemble` | Average two reflected predictions |
| `--aspect` | Rectangular input grid, optional quality/speed tradeoff |

Use `ben3-mlx --help` for all arguments. Python batch API: `model.inference(images, batch_size=2)`; streaming API: `model.iter_inference(images, batch_size=1)` and `model.iter_masks(images, batch_size=1)`.

### Video

Requires FFmpeg.

```sh
ben3-mlx-video input.mp4 -o foreground.mov --refine-edges
ben3-mlx-video input.mp4 -o foreground.mkv --low-memory
```

MOV (qtrle) and MKV (FFV1) preserve RGBA losslessly. The video CLI defaults to FP16 and batch 1. Optional `--temporal` stabilizes alpha between frames; `--keyframe-reuse` approximates masks for low-motion frames. Both may introduce artifacts. Output is silent and constant-frame-rate.

## Limitations

The port uses the public BEN3 generator, not the proprietary MHFNet. Transparent interiors and ambiguous or occluded foregrounds remain difficult. Optional processing is not guaranteed to improve every image. Measured FP16 streaming throughput is about 3.39 fps at 1024px on M1 Max, excluding encoding.

## License

Implementation: [MIT](LICENSE). Model weights incorporate DINOv3 parameters and are subject to the [DINOv3 License](DINOV3_LICENSE.md) and upstream terms. See the [model card](https://huggingface.co/kikuta/BEN3-MLX) for checkpoint provenance.

Upstream: [BEN3](https://github.com/PramaLLC/BEN3), [DINOv3](https://github.com/facebookresearch/dinov3), [DPT](https://github.com/isl-org/DPT), [S3OD](https://github.com/KupynOrest/s3od).
