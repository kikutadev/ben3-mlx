# BEN3 MLX

Native Apple Silicon inference for the public BEN3 multi-hypothesis background removal generator. **Early development:** image inference is functional; additional quality and performance validation is in progress. The Python implementation uses MLX, with no PyTorch, Transformers, CUDA or ComfyUI dependency at runtime. This is an independent port, not an official Prama release.

## Install and run

Requires an Apple Silicon Mac, Python 3.10+ and a supported macOS/MLX version.

```sh
python -m pip install git+https://github.com/kikutadev/ben3-mlx.git
ben3-mlx input.jpg -o output --mask --precision fp16
ben3-mlx a.jpg b.jpg -o output --batch-size 2
```

The default 1024-pixel model input matches upstream preprocessing. The alpha mask is resized to the original image dimensions. FP32 is the conservative default; FP16 is optional. The first run downloads the matching safetensors checkpoint from the pinned native [Hugging Face model repository](https://huggingface.co/kikuta/BEN3-MLX). Use `--weights /path/to/ben3.safetensors` for a local file. Read the weight license before downloading.

```python
from PIL import Image
from ben3_mlx import BEN3

model = BEN3(precision="fp16")
model.inference(Image.open("input.jpg")).save("foreground.png")
# model.predict_masks([image1, image2]) -> list of uint8 alpha arrays
# model.inference([image1, image2], batch_size=2) -> list of RGBA images
```

The API returns RGBA images rather than the upstream (foreground, mask) tuple. Mask values remain soft, not thresholded. Existing source alpha is replaced by the predicted alpha, as in upstream.

## Architecture

- DINOv3 ViT-B/16, 2D RoPE, class/register tokens, four intermediate features
- DPT feature projections, multi-scale fusion and three hypothesis mask heads
- Classifier-based mask selection; FP32 average pooling even in FP16 mode
- MLX fused scaled dot-product attention; NHWC convolution
- Strict tensor key and shape checking, OIHW/IOHW to MLX conversion

## Validation (early development)

Apple M1 Max, 32 GB, MLX 0.32.2, PyTorch 2.10.0 CPU (4 threads), Transformers 5.17.0. The third-party FP32 safetensors checkpoint was verified element-for-element against the official PTH (371 tensors). Both engines use identical normalized input. Forward-only warm timing from one measured warm call per case; no file decoding, loading or output encoding included. These are initial measurements, not a statistical benchmark; other workloads may affect timing.

| Input | Resolution | MLX precision | CPU reference s | MLX warm s | MLX peak GB* | Alpha MAE | Mask IoU |
|---|---:|---|---:|---:|---:|---:|---:|
| Character still | 1024 | FP32 | 5.993 | 0.465 | 3.377 | 9.64e-9 | 1.000000 |
| Character still | 1024 | FP16 | 5.999 | 0.328 | 1.885 | 8.92e-6 | 0.999960 |
| Illustration (local, not distributed) | 1024 | FP16 | 5.877 | 0.324 | 1.885 | 3.92e-5 | 0.999895 |

*MLX allocator peak, decimal GB, including resident model weights; not total process RSS. FP16 benchmark casts the verified FP32 weights; the separately distributed FP16 checkpoint was also verified against FP32 cast to its stored dtype (371/371 tensors identical), and its automatic download and inference passed in a clean MLX 0.32.5 environment. IoU uses a 0.5 alpha threshold. Maximum alpha errors on the two FP16 images were 0.0267 and 0.0389 respectively. These comparisons measure numerical agreement, not accuracy against human ground truth.

For reproducibility the public character example is `examples/character-still.jpg` at [gary149/h3-game-sprites d129557](https://github.com/gary149/h3-game-sprites/tree/d1295576a3debe364d7d8a6023cfc7a9835e6522). Download or supply the image yourself; no test images are redistributed.

```sh
python -m pip install -e '.[test]'
pytest -q tests/test_model.py
# Optional development-only PyTorch reference:
git clone https://github.com/PramaLLC/BEN3 research/upstream
git -C research/upstream checkout 852e1a702beec9ab1d2fed2f09c9e36899f14c4e
python -m pip install torch==2.10.0 transformers==5.17.0 safetensors
python tests/compare_upstream.py --weights weights/ben3.safetensors --image character-still.jpg --size 1024 --precision fp32
```

## Scope and limitations

Only the public generator is included. The proprietary MHFNet fusion network is not available. Images and bounded batches are supported; video CLI, broader benchmark, comparison against MPS and package publication are still pending. FP16 is not guaranteed to match the reference on all boundary pixels.

## Licensing and provenance

The independent port's source is MIT (see LICENSE). Model weights are **not** included, and are not covered solely by this MIT license. They incorporate Meta DINOv3 parameters subject to the [DINOv3 License](DINOV3_LICENSE.md). Users must comply with the upstream terms. No Meta implementation source is bundled. The independent architecture implementation was checked against the upstream BEN3 and Hugging Face Transformers behavior.

- [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3), commit `852e1a702beec9ab1d2fed2f09c9e36899f14c4e`; upstream README states MIT subject to applicable third-party terms.
- [Official weights](https://huggingface.co/PramaLLC/BEN3), revision `7b3e49e2b12e5ea3fc18ca52a410dc9fe3e9f538`.
- [StudioYebisu safetensors conversion](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI), revision `daa332318560b94800483f8670cbaf0c5dd1c4e9`.
- [DPT](https://github.com/isl-org/DPT), [S3OD](https://github.com/KupynOrest/s3od), [DINOv3](https://github.com/facebookresearch/dinov3).

## Native checkpoint export and distribution

Native weights use `ben3_layout=mlx-nhwc-v1` safetensors metadata. To export from the verified original-layout FP32 checkpoint:

```sh
python tools/export_weights.py weights/ben3.safetensors weights/hf-release/model.fp16.safetensors --precision fp16
python tools/export_weights.py weights/ben3.safetensors weights/hf-release/model.fp32.safetensors --precision fp32
```

The native [kikuta/BEN3-MLX](https://huggingface.co/kikuta/BEN3-MLX) checkpoints are published and pinned at revision `06c94174e49bfec41a15298fcfc3ff79d2d185d1`. For an explicit repository, load it with `BEN3.from_pretrained(repo_id, revision=commit_sha, precision="fp16")` or the CLI's `--repo-id` and `--revision`. Use the model card template in `release/model-card.md` with the actual repository ID, and include both license files. No Git LFS checkout is required.

### Selected-hypothesis optimization

Same M1 Max, MLX 0.32.5, 1024px local illustration, two warm-ups and median of five synchronized forward calls:

| Precision / batch | Baseline seconds | Selected-only seconds | Baseline peak GB | Selected-only peak GB |
|---|---:|---:|---:|---:|
| FP16 / 1 | 0.352 | 0.330 | 1.887 | 1.710 |
| FP32 / 1 | 0.486 | 0.438 | 3.381 | 3.419 |
| FP16 / 2 | 0.692 | 0.635 | 3.403 | 2.732 |

All three tested soft alpha arrays were bit-identical. Peak numbers include model weights; FP32 single-image peak did not improve. A custom Metal resize was tested but rejected due to higher single-image peak and FP16 drift. Native exported FP32/FP16 checkpoints reproduced the same alpha arrays bit-for-bit on the local illustration. Both published checkpoints were downloaded without authentication, verified by SHA-256 against local exports, and used successfully for 1024px inference.
