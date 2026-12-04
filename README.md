# BEN3 MLX

[![BEN3 MLX — one illustration, original and transparent output separated by a comparison slider](docs/assets/gallery-preview.jpg)](https://kikutadev.github.io/ben3-mlx/)

**[Interactive demo](https://kikutadev.github.io/ben3-mlx/)** · **[日本語ギャラリー](https://kikutadev.github.io/ben3-mlx/index-ja.html)** · [Performance](https://kikutadev.github.io/ben3-mlx/performance.html) · [性能検証（日本語）](https://kikutadev.github.io/ben3-mlx/performance-ja.html)

Click the image to try the interactive comparison.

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

Only the public generator is included. The proprietary MHFNet fusion network is not available. Images, bounded batches and constant-rate video are supported; package publication is still pending. FP16 is not guaranteed to match the reference on all boundary pixels.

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

### Low-memory mode and resolution/quantization study

Use `BEN3(precision="fp16", low_memory=True)` or add `--low-memory` to the CLI. This processes each decoder residual block in 64-row stripes with a two-row halo, without resizing the model input or quantizing weights. It is opt-in because changed convolution shapes may alter floating-point accumulation at some pixels.

15 images, 1024px, three timed forward calls per image after a warm-up (median of image medians). The ground-truth metrics use only eight labeled DIS5K examples, not the full benchmark.

| Mode | Median allocator peak (GB) | Worst allocator peak (GB) | Mean labeled IoU | Mean labeled MAE |
|---|---:|---:|---:|---:|
| FP32 | 3.398 | 3.398 | 0.966155 | 0.014016 |
| FP32 low-memory | 2.569 | 2.569 | 0.966156 | 0.014016 |
| FP16 | 1.699 | 1.699 | 0.966157 | 0.014006 |
| FP16 low-memory | 1.285 | 1.553 | 0.966154 | 0.014005 |

Minimum low-memory/reference mask IoU was 0.999735 (FP16) and 0.999998 (FP32) across the 15 images. Maximum soft-alpha difference was 0.0332 and 0.000034 respectively. FP16 ordinary/low-memory median latency was 0.295/0.314 seconds; other concurrent GPU jobs affected timings, so this is not a controlled speedup claim. Peak is the MLX allocator metric, not system RSS.

Resolution sweep (same eight labeled examples, FP16; high resolutions use low-memory mode): mean IoU at 512/768/1024/1280/1536 was 0.93874/0.96206/0.96616/0.94068/0.92899. High resolution improved some examples but failed badly on one thin-object example, so 1024 remains the default. These eight samples are category-biased and cannot establish performance on all DIS5K.

Encoder linear-only 8-bit and 4-bit weight quantization (group size 64) reduced resident parameter bytes from 232 MB to 153 MB and 110 MB, respectively, but minimum mask IoU against FP16 was 0.99050 and 0.94380 on five illustrations. Worst mean soft-alpha error on the reference's partially transparent band was 0.0640 and 0.6098; quantization is not shipped as a quality-preserving default. Batch-norm folding, moving pointwise projection before resize, explicit graph barriers and transpose-convolution pixel shuffle were investigated; no reliably superior quality/speed/memory tradeoff was established.

For reproducibility, `tests/bench_quality.py` accepts an image/label manifest and saves row-level metrics. See [frontier measurements](benchmarks/frontier-20261203.json). The public test photograph was OpenCV 4.12.0 `samples/data/messi5.jpg`; the glass/hair crop was from StudioYebisu's `assets/krea2_anime_samples.png` at the pinned conversion revision (crop rectangle 24,68,564,879). DIS5K sample IDs and selection rule are in the report. The original and low-memory masks were compared at a common 1024 square grid; binary dataset labels do not measure true glass matting. The visual review of the glass/hair example found similar FP16/FP32 cutouts but remaining foreground foliage and baked-in background within the glass.


### Apple GPU comparison (PyTorch MPS vs MLX)

M1 Max 32 GB, PyTorch 2.10.0 MPS vs MLX 0.32.2, published MLX commit `74b9035` (not the later low-memory mode). Five common images: DIS5K stairs and tank, a local detailed illustration, PyTorch Hub dog and scikit-image astronaut. Identical FP32 source checkpoint, precision, normalized input at 1024×1024, batch 1. Two warm-ups and three synchronized forward calls per image; median of image medians. CPU fallback disabled.

| Precision | Official MPS | MLX all heads | MPS selected + skip unused block | MLX selected | Speedup vs matched MPS |
|---|---:|---:|---:|---:|---:|
| FP32 | 1016 ms | 642 ms | 940 ms | 579 ms | 1.62× |
| FP16 | 924 ms | 453 ms | 935 ms | 405 ms | 2.31× |

MLX all-head mode still skips the unused final ViT block; the matched MPS column skips that block, final norm and unused mask heads. These MPS changes produced identical alpha to stock MPS on all five images. FP32 masks had 1.0 thresholded IoU between engines; FP16 minimum IoU was 0.999481, mean edge absolute error per image at most 0.001536 on the 0–1 alpha scale. This is agreement with upstream, not independent matting accuracy; both engines left small residual background fragments on the illustration and grass around the dog. MPS driver allocation and MLX allocator peak measure different things, so no memory reduction ratio is claimed. See [full measurements](benchmarks/mps-20261203.json) and `tests/bench_mps.py --help`. Timing does not include preprocessing or PNG encoding.

### Inference-only pruning, low-memory pooling and optional flip ensemble

The runtime strictly validates the entire checkpoint and then releases tensors that are unreachable in the public generator forward: the final encoder block and normalization, unused mask token, and unused deepest-fusion skip residual. Native export retains the full checkpoint. No weights need to be re-downloaded.

FP16 resident parameter bytes fall from 232.2 MB to 215.7 MB (7.1%); FP32 from 464.4 MB to 431.3 MB. Six FP16 and three FP32 real-image tests preserved the selected alpha exactly. Optional low-memory mode additionally accumulates the classifier's FP32 average pooling in 32-row groups; its output matched the prior low-memory path on the six FP16 images. Peak allocator memory was 1.266 GB across all six, and 1.268 GB on a new 16-image labeled subset (versus 1.683 GB for the ordinary path). These figures are allocator metrics, not total process RSS.

For difficult objects, optionally average the original and horizontally flipped predictions:

```python
model = BEN3(precision="fp16", low_memory=True, flip_ensemble=True)
```

CLI: `--flip-ensemble`. Two sequential forwards retain only the first soft alpha between passes. The ensemble is not the proprietary MHFNet fusion network and is not a guaranteed matting improvement.

On 16 additional DIS5K examples (offsets 73, 147, 219, 421 in each of the four test splits):

| FP16 mode | Mean labeled IoU | Mean labeled MAE | Median forward seconds | Worst allocator peak GB |
|---|---:|---:|---:|---:|
| Ordinary | 0.923922 | 0.013610 | 0.425 | 1.683 |
| Low-memory | 0.923926 | 0.013610 | 0.443 | 1.268 |
| Flip ensemble | 0.934027 | 0.013627 | 0.851 | 1.687 |

Flip ensemble improved binary IoU in 13/16 images, but slightly increased mean absolute error and cost two forwards. It is opt-in. Low-memory minimum IoU relative to ordinary FP16 was 0.998642; maximum soft-alpha error was 0.0447. Latencies are indicative because of other GPU workloads. Binary labels are not a true alpha-matting benchmark.

Selective 8-bit affine group-64 quantization of encoder MLP, down-projection or first three blocks saved 49, 24 or 20 MB of weights, respectively, but showed boundary errors (worst per-pixel alpha differences 0.296, 0.102, 0.122). Not shipped. Packed QKV and graph compilation did not demonstrate a reliable speed/memory win; retained the original implementation.

See [measurements](benchmarks/selective-precision-20261203.json). Reproduce the expanded subset with `python tools/fetch_dis_subset.py research/dis --offsets 73 147 219 421` and `python tests/bench_quality.py research/dis/manifest.json --precision fp16`, optionally adding `--low-memory` or `--flip-ensemble`.

### Optional full-resolution alpha boundary refinement

```python
model = BEN3(precision="fp16", low_memory=True, refine_edges=True)
```

CLI: `--refine-edges`. This applies a luminance-guided local linear filter to uncertain alpha boundaries at the source image resolution, before the existing 8-bit PNG conversion. It uses CPU OpenCV, adds no model weights or second forward, and processes 256-row stripes with a two-radius halo to bound intermediate memory. The default output remains unchanged. It can be combined with `--flip-ensemble`.

AIM-500 subset study (15 development and 14 separately selected holdout images, 1024px FP16 inference; metrics at original resolution):

| Metric (29-image mean) | Ordinary | Refined |
|---|---:|---:|
| Alpha MAE | 0.017525 | 0.016845 |
| Alpha MSE | 0.008474 | 0.007629 |
| MAE on partially transparent label pixels | 0.191081 | 0.163223 |
| Binary IoU | 0.957635 | 0.961375 |

Partial-alpha MAE improved on all 29 images; overall MAE improved on 25/29. Median CPU refinement time was 21.7 ms. The holdout partial-alpha MAE was 0.197837 before and 0.167667 after. The dataset viewer served 26 JPEG-reencoded labels and three PNG labels; these are exploratory subset measurements, not the canonical lossless AIM-500 benchmark. Refinement cannot recover missing objects or correct large interior transparency errors (e.g., a plastic bag incorrectly predicted as opaque). Visual compositing confirmed this limitation.

A 3840x2160 resized photograph with all three optional switches (low-memory, flip ensemble and refinement) completed in 2.22 s with a 1.270 GB MLX allocator peak. This is a single end-to-end sample, not a controlled GPU throughput benchmark or total process RSS measurement.

Fused custom Metal RoPE produced bit-identical alpha on four FP16 images, but alternating trials under concurrent GPU load did not establish a reliable speed benefit. The stock implementation remains in use.

Reproduce the alpha evaluation with `tools/fetch_aim_subset.py` (see offsets in [measurements](benchmarks/alpha-refinement-20261203.json)) followed by `python tests/bench_alpha.py research/aim/manifest.json --report research/aim-result.json`. Dataset images are not bundled.

### Streaming video (lossless alpha)

With `ffmpeg` installed, run:

```sh
ben3-mlx-video input.mp4 -o foreground.mov --low-memory --refine-edges
ben3-mlx-video input.mp4 -o foreground.mkv --low-memory --temporal
```

The MOV uses QuickTime Animation (qtrle); MKV uses FFV1 with BGRA. Both preserve every output RGBA pixel losslessly. The default video precision is FP16, batch size 1. The output is silent and constant-frame-rate using the nominal input rate; variable frame timestamps and audio are not copied. An existing output is never overwritten. FFV1 is more compact but MOV may be easier to use in editing software.

Python streaming API: `model.iter_inference(images, batch_size=1)` yields RGBA images from any image iterable; `model.iter_masks(images, batch_size=1)` yields (EXIF-oriented source image, uint8 alpha). Consume the iterator incrementally for bounded memory. The list-returning image APIs remain available.

Optional `--temporal` applies one-frame-history motion compensation using CPU OpenCV DIS optical flow, forward/backward and photometric confidence, and a mask-difference gate. It is a heuristic, not a trained video matting network. A luminance discontinuity resets the history; difficult cuts, occlusion, rapid or nonrigid motion can still cause artifacts. Off by default.

M1 Max 32 GB, 1024px FP16 inference on 16 frames of a 1536x1024 illustration clip, warm-up excluded; includes decoding and mask/RGBA conversion, not video encoding:

| Mode | Frames/s | MLX peak GB |
|---|---:|---:|
| Batch 1 | 3.11 | 1.69 |
| Batch 2 | 3.22 | 2.41 |
| Batch 4 | 3.14 | 4.39 |
| Batch 1 low-memory | 2.97 | 1.27 |

The 60-frame low-memory + edge-refinement end-to-end MOV run took 21.39 s (2.81 fps). All decoded alpha frames matched the inference output byte-for-byte. MLX active memory remained 224.1 MB at frames 1/16/32/60 and peak stabilized at 1.268 GB; process high-water RSS at frame 60 was 599.7 MB, a separate metric. Re-encoding to FFV1 reduced the two-second clip from 116.1 MB to 86.5 MB with all 60 RGBA frame hashes identical; direct MKV encoding also matched the first four frames.

Motion-compensated stabilization reduced known-motion-aligned alpha differences by 22.7%, 5.8%, and 10.6% on three translated AIM-500 stills (animal, plant, transparent object), with a slightly lower mean absolute error against their transformed masks in all three cases. The median additional filter time was about 15 ms at 768x512. These are synthetic translation tests, not proof of stability on arbitrary natural video. A 12-frame animated illustration clip with temporal + refinement + low-memory also encoded successfully and sampled frames were visually checked.

See [video measurements](benchmarks/video-20261203.json), `tests/bench_video.py` and `tests/bench_temporal.py`. Use `python tools/fetch_aim_subset.py research/aim --offsets 47 217 489` to recreate the known-motion inputs. Source video and test images are not redistributed.

### Optional rectangular inference

Use `BEN3(precision="fp16", aspect=True)` or `--aspect` in either CLI. The long side remains 1024 by default; the short side is rounded to a multiple of 32 and clamped to at least 75% of the long side. This reduces distortion but does not fully preserve extreme aspect ratios. Square input remains the default. Mixed-grid batches are processed in order.

On eight additional AIM-500 viewer samples, median forward latency was 396 ms square vs 287 ms rectangular. Mean IoU was 0.979027 vs 0.977064; soft-pixel MAE 0.182010 vs 0.186107. With optional edge refinement, rectangular soft-pixel MAE was 0.152792, but overall MAE remained higher than unrefined square (0.008163 vs 0.007743). Initial eight DIS5K samples had mean IoU 0.917113 vs 0.910606; worst individual drop 0.02138. These are subset tests, not full dataset scores.

Paired 16-frame video runs with low-memory mode: mean 2.21 fps square vs 2.98 fps rectangular, peak allocator usage 1.403 vs 1.190 GB; mean alpha difference relative to square 0.00220. Timing varies with GPU contention. No encoding included in timing.

Final projection/mask convolution fusion and transposed-convolution reassembly fusion were evaluated but not adopted: no reliable speed win, numerical differences. Reassembly fusion saved about 94 MB peak in five FP16 examples. See [measurements](benchmarks/aspect-fusion-20261203.json). Reproduce the holdout with `python tools/fetch_aim_subset.py research/aim --offsets 62 98 134 170 242 314 386 494`, then `python tests/bench_aspect.py research/aim/manifest.json --report research/aspect.json --refine-edges`.

### Bounded selected-mask head

Low-memory mode also stripes the selected mask head into 256 input rows, with a three-row halo and cropping after the full convolution/transposed-convolution chain. It is enabled only when the head output grid is exactly twice its input grid; other shapes use the original path. The normal (non-low-memory) mode is unchanged.

Paired 1024px tests on six AIM-500 viewer images reduced FP16 peak allocator usage from 1.266 to 1.223 GB and FP32 from 2.532 to 2.267 GB. Minimum binary mask IoU relative to the previous low-memory schedule was 0.999952 (FP16) and 1.0 (FP32); maximum per-pixel alpha differences were 0.007813 and 0.00000632. These measure numerical agreement, not ground-truth matting quality. Rectangular FP16 inference also passed (minimum IoU 0.999851). Timing varied with GPU activity; no reliable latency gain is claimed.

On 12 frames of a local illustration, batch 2 peak fell from 2.306 to 1.833 GB, with almost unchanged throughput (1.427 vs 1.419 fps during this loaded run). Mean alpha difference after 8-bit conversion was 7.44e-7. Batch 1 peak fell from 1.268 to 1.229 GB. Encoder query/MLP chunking, eager decoder scheduling and forced fused attention did not establish a better memory/latency tradeoff; original paths retained.

See [measurements](benchmarks/mask-head-20261203.json) and `tests/bench_mask_head.py`. Recreate the six inputs using `python tools/fetch_aim_subset.py research/aim --offsets 47 115 217 278 387 489`, then run `python tests/bench_mask_head.py research/aim/manifest.json --report research/head.json`.

### Optional keyframe mask reuse (video only)

```sh
ben3-mlx-video input.mp4 -o foreground.mkv --low-memory --keyframe-reuse
```

This is an approximate, opt-in acceleration for low-motion clips, not Transformer feature caching. It retains one fully inferred keyframe's RGB and uint8 alpha, uses bidirectional optical flow and strict photometric, boundary, foreground-area and local-change gates, and warps its alpha at source resolution. At most three approximate frames are emitted before a new full inference. Identical RGB frames may reuse the keyframe exactly. It never propagates from an already propagated mask. Only batch size 1 is supported. Tiny objects, illumination changes, occlusion, or semantic changes may escape the heuristic; for maximum fidelity leave the option off.

Final production tests, same frames and native source dimensions, FP16 low-memory, decode and mask conversion included, video encoding excluded:

| Clip | Frames / reused | Baseline seconds | Reuse seconds | Worst IoU vs full inference |
|---|---:|---:|---:|---:|
| Low-motion illustration | 16 / 12 | 28.78 | 7.98 | 0.996347 |
| Real pedestrian motion | 12 / 0 | 21.68 | 20.22 | 1.000000 |
| Character animation | 12 / 1 | 22.22 | 20.37 | 0.998494 |

A separate earlier illustration run took 13.67 vs 4.67 seconds. GPU contention varied significantly; exact speedups are workload-dependent. The robust result is the 75% reduction in model forwards on the low-motion clip, not a universal acceleration. Worst per-frame mean alpha error was 0.001064 (illustration); worst mean error on the baseline's partial-alpha band was 0.05569. Real motion rejected all reuse and did not change masks. Peak MLX allocator use remained approximately 1.22 GB; additional CPU history is not included. Three synthetic localized occlusion patterns and abrupt luminance change were rejected. A four-frame FFV1 integration with refinement and temporal blending passed. No natural-video alpha ground truth was evaluated.

Fixed-grid RoPE caching and non-overlapping patch convolution rewritten as a matrix multiply produced bit-identical results on three FP16 images, but did not establish a reliable speed or memory win. Not adopted.

See [measurements](benchmarks/keyframe-reuse-20261203.json) and `tests/bench_keyframes.py`.

### Optional foreground RGB decontamination

Use `BEN3(precision="fp16", refine_edges=True, decontaminate=True)` or `--decontaminate` in either CLI. This estimates local background colors from confident transparent pixels, then applies a regularized inverse composite to reduce background-colored halos. A background variance gate avoids correction in ambiguous textured regions. It does not change alpha or fully opaque RGB pixels, and runs in CPU stripes. In video it is applied after final alpha processing. Default RGB output is unchanged.

Synthetic known-composite evaluation (12 cases per alpha condition, including fine strands, thin fibers and translucent fabric):

| Alpha condition | Original composite MAE | Corrected MAE |
|---|---:|---:|
| Exact | 0.011606 | 0.010911 |
| Blurred | 0.012813 | 0.012184 |
| Shifted | 0.012886 | 0.012371 |

These are synthetic RGB compositing metrics, not a full natural-image matting benchmark. The largest individual regression after gating was 0.0000044. On five frames of an existing Muse-generated 768x1120 dance clip, CPU correction took a median 82 ms; visual inspection showed reduced light halos in some hair regions. A four-frame FFV1 integration with temporal stabilization passed. The filter cannot recover missing foreground or guarantee accurate original foreground colors.

24 sampled frames (every third frame) from the same 72-frame clip were evaluated separately: the keyframe gate rejected all approximate reuse, independent masks were identical to the reuse output, and MLX peak was 1.221 GB. This does not establish performance at native 24 fps or true video-alpha accuracy. Studio submissions initially failed twice at window detection, but a new video was subsequently generated through the existing Muse desktop worker and recovered from the preview save dialog.

The new 1280x720, 24 fps, 10-second Muse garden-dance video was evaluated at 24 evenly spaced frames plus 16 consecutive native-rate frames. All 40 evaluations rejected approximate keyframe reuse and retained the independent masks. MLX peak was 1.221 GB; median inference 1.37/1.45 seconds under concurrent GPU load. Five additional composited frames were inspected with RGB correction (median CPU cost 63.4 ms); the subject was retained, but some foliage remained attached near the dress and transparent fabric retained baked-in color. An eight-frame FFV1 encoding with refinement, temporal stabilization and RGB correction passed (1.226 GB MLX peak). These are sampled/short-segment tests without ground-truth alpha, not a full 240-frame validation.

See [measurements](benchmarks/generated-motion-20261203.json), `tests/bench_color.py` and `tests/bench_generated_video.py`. The private source clip is not bundled.

### Optional native multi-hypothesis consensus

Use `BEN3(precision="fp16", low_memory=True, hypothesis_ensemble=True)` or `--hypothesis-ensemble` in either CLI. Instead of selecting just one of BEN3's three masks, this evaluates all three using a shared encoder/decoder, then averages only candidates with model-grid mean absolute alpha disagreement below 0.015 and binary IoU above 0.95 relative to the classifier-selected mask. The original candidate is always included. This is a heuristic, not a new trained model; leave it off to preserve original selection. The all-head path uses halo stripes in low-memory mode. `forward_hypotheses(x)` exposes the three soft masks and raw classifier logits on normalized NHWC input.

On 16 additional AIM-500 viewer samples (production API, 1024 FP16 low-memory), mean alpha MAE was 0.008253 vs 0.007749, partial-alpha MAE 0.205600 vs 0.191310, and binary IoU 0.971273 vs 0.972833. Median end-to-end image latency was 369 vs 399 ms; peak MLX allocator use 1.221 vs 1.417 GB. With guided refinement, partial-alpha MAE was 0.174223 vs 0.164255. Three individual holdout images worsened in overall MAE. The holdout contains salient-object labels, not transparent-object labels; the earlier 16 development samples included transparent objects and showed that naive averaging can fail severely. All these are viewer-subset measurements, not canonical dataset scores.

A new Muse-generated cat video (1280x720, 24 fps, 240 frames) was evaluated at every frame, plus 48 consecutive frames of the earlier generated garden video. Mean motion-aligned edge alpha difference with consensus + refinement + temporal stabilization decreased from 0.06080 to 0.05675 on the cat and 0.05179 to 0.04642 on the garden clip. Consensus alone slightly increased motion difference on the cat. Neither video has ground-truth alpha. On the cat, the lowest classifier/consensus IoU was 0.97376; furniture was sometimes incorrectly included. Testing all three heads at 1024 and 1536 on three occluded frames did not solve subject isolation consistently. This is a semantic foreground-selection limitation, not simply an edge-resolution limitation. Six-frame FFV1 export with consensus, refinement, temporal blending and RGB correction passed.

See [measurements](benchmarks/hypothesis-ensemble-20261203.json), `tests/bench_hypotheses.py` and `tests/bench_hypothesis_video.py`. Recreate the holdout with `python tools/fetch_aim_subset.py research/aim --offsets 12 35 79 103 152 188 233 267 303 348 397 441 467 477 498 54`, then run `python tests/bench_hypotheses.py research/aim/manifest.json --report research/hypotheses.json`.

### Pointwise projection dispatch (2026-12-04)

The normal square-grid path now evaluates stride-one 1x1 convolutions as NHWC matrix multiplications, preserving the checkpoint layout. Rectangular grids and low-memory mode keep the original convolution path: unrestricted GEMM increased rectangular peak allocation by about 101 MB, and low-memory mode showed no peak-memory benefit.

M1 Max, 1024px, batch 1, two warm-up forwards (one per path), alternating synchronized pairs on two retained Muse clips (frame at 3 s):

| Precision | Previous peak GB | GEMM peak GB | Peak reduction | Paired median latency range (previous / GEMM) |
|---|---:|---:|---:|---:|
| FP16 | 1.691 | 1.594 | 5.7% | 303.5–303.6 / 301.4–301.6 ms |
| FP32 | 3.382 | 3.188 | 5.7% | 396.4–396.5 / 391.0–393.8 ms |

Additional frames at 7 s and the upstream example sheet preserved thresholded mask IoU of 1.0 in all tested comparisons; maximum soft-alpha difference was 0.0004883 (FP16) or 0.00000012 (FP32). Rectangular fallback reproduced the previous masks exactly on the two clips. These are upstream-output agreement tests, not independent alpha accuracy. The latency benefit is small and workload-dependent; this is primarily a memory optimization. See [paired measurements](benchmarks/pointwise-20261204.json) and `tests/bench_pointwise.py`. Earlier experimental dispatch rows include rejected modes; production uses square grids outside low-memory mode only. Native published weights are unchanged.

### Current native GPU profiling and matched MPS rerun (2026-12-04)

M1 Max, two retained Muse video frames (garden and cat, 3 s), identical normalized 1024px input and source checkpoint, batch 1. Selected mask only, unused final encoder block skipped in both engines. Two warm-ups and four synchronized GPU timings per frame. PyTorch MPS CPU fallback disabled. These were consecutive engine runs, not alternating engines; unrelated GPU activity was observed during this session, but timings within these runs were stable. Report medians of the two per-image medians.

| Precision | Current MLX | Matched MPS | Speedup | Minimum thresholded IoU (MLX vs MPS) |
|---|---:|---:|---:|---:|
| FP16 | 287.3 ms | 609.2 ms | 2.12x | 0.999884 |
| FP32 | 384.2 ms | 682.6 ms | 1.78x | 1.000000 |

Worst per-image partial-alpha MAE against MPS was 0.002483 (FP16) and 0.00000194 (FP32). These are numerical agreement measurements, not ground-truth quality. MLX allocator peaks were 1.594/3.188 GB, not directly comparable to MPS driver allocation. Decode/encode and preprocessing are excluded. See [current matched GPU measurements](benchmarks/mps-current-20261204.json), generated with the existing `tests/bench_mps.py` using the two decoded frames as a manifest.

Synchronized FP16 stage profiling in a lower-contention interval: embedding ~1.6 ms, attention plus normalization/residual ~109 ms, MLP plus normalization/residual ~56 ms, decoder/classifier ~75 ms, mask head ~53 ms. Stage barriers and retained intermediate tensors affect execution, so sums are not an end-to-end benchmark. Attention is the largest stage.

- Padding tokens to a multiple of 32 and masking padded keys gave identical masks but slowed inference from ~287 to ~300 ms in stable paired trials.
- Deepest-first decoder projection produced identical masks with no reliable benefit; eager evaluation increased peak from 1.594 to 1.714 GB.
- Ordinary-path chunked classifier pooling showed no memory or reliable latency advantage.
- Low-memory residual stripes (32/96/128 vs 64) and mask head stripes (128/192/384 vs 256) were screened. A 32-row residual stripe saved ~30 MB but was slower; 128 rows raised peak ~187 MB. The 384-row head had some faster FP16 batch-1 timings under GPU contention but raised batch-2 peak by ~302 MB and slowed FP32. These schedules also change floating-point accumulation. None adopted.

Reproduce the experimental variants with `python tests/bench_stages.py garden.mp4 cat.mp4`; for the low-memory sweep add `--low-memory --variants stripe32 stripe96 stripe128 head128 head192 head384`. See [stage and schedule measurements](benchmarks/stages-20261204.json). The reports retain raw timings, including high-contention trials. Production defaults and published weights are unchanged.

### Original-resolution alpha evaluation (2026-12-04)

The original-resolution [AIM-500 mirror](https://huggingface.co/datasets/nobg/AIM-500) default parquet is pinned at `d448a90ad3769eae2264086724cf7c8d03404a3b`, verified against its published SHA-256 `26ebf8c39e7c4e2e7fcf7daaf1e415eeb76a49bb809cb8f7d81cf102f0aeb1ef`. The mirror states the bytes match the authors' dataset; the original Google Drive files were not independently fetched. Every evaluated alpha decoded from PNG, at matching original image dimensions, without preview JPEG conversion.

52 distinct images, two interleaved stratified subsets of 26 (each 8 transparent, 3 each of six other categories). FP16 low-memory, 1024 square model grid, 8-bit source-resolution alpha as in the public API. Report mean per-image whole-image MAE, SAD (sum of absolute errors / 1000), and partial-alpha MAE on ground-truth alpha in (0.01, 0.99). Thresholded IoU is auxiliary, not a substitute for alpha metrics. These deliberately oversample transparency; not the full 500-image score.

| Mode | Holdout MAE | Holdout partial-alpha MAE | Holdout SAD | Holdout IoU |
|---|---:|---:|---:|---:|
| Classifier-selected | 0.040659 | 0.258574 | 66.302 | 0.793474 |
| Luminance refinement | 0.040204 | 0.230215 | 65.586 | 0.795733 |
| Native consensus | 0.040312 | 0.247236 | 65.712 | 0.794635 |
| Consensus + luminance refinement | 0.039965 | 0.224816 | 65.176 | 0.796642 |
| Experimental consensus + RGB refinement | 0.039901 | 0.227100 | 65.056 | 0.796325 |

Consensus plus luminance refinement reduced holdout partial-alpha MAE by 13.1% and whole-image MAE by 1.7%; 18/26 improved in whole-image MAE. The development set showed the same direction (partial-alpha MAE 0.227181 to 0.179341). On the eight transparent holdout images alone, IoU was 0.379010 to 0.381295 and MAE 0.114574 to 0.113199: neither method reliably recovers transparent interiors. On the other 18, partial-alpha MAE fell from 0.208981 to 0.162209. Defaults remain unchanged. The RGB-guided experimental variant slightly improved whole-image MAE but worsened partial-alpha MAE and IoU relative to luminance refinement on both subsets; not adopted. RGB filtering alone cost ~100 ms median on each subset.

Reproduce using the pinned original parquet (download by HTTPS, not Git LFS checkout), install `pyarrow` for the evaluation only, and run `python tests/bench_aim_original.py research/aim500-original.parquet --part 0 --rgb-guide --report research/aim-dev.json`, then part 1. Raw results: [development](benchmarks/aim-original-dev-20261204.json), [holdout](benchmarks/aim-original-holdout-20261204.json). Dataset: Li, Zhang and Tao, Deep Automatic Natural Image Matting (IJCAI 2021). No dataset bytes are redistributed here.

### GELU arithmetic screening

The exact GELU remains the default. FP16 paired trials on the same two Muse inputs, 1024 square, four alternating timed pairs, showed the tanh approximation was slower (~292 vs 287 ms) and the sigmoid approximation showed no material speed benefit while causing maximum alpha error up to 0.898 and minimum IoU 0.988246. Neither reduced allocator peak. See [arithmetic measurements](benchmarks/encoder-arithmetic-20261204.json) and `tests/bench_stages.py --variants gelu_tanh gelu_sigmoid`.

### Full AIM-500 original-resolution benchmark (2026-12-04)

All 500 images from the pinned original-resolution parquet above were evaluated, with the exact same FP16, low-memory, 1024-square checkpoint and source-resolution uint8 alpha as the public API. No test images were generated or redistributed. Whole-image SAD/MSE/MAD, gradient (sigma=1.4, squared magnitude error / 10), and connectivity (4-connected largest intersection component, threshold step 0.1, theta 0.15, /1000) follow the definitions in [AIM core/evaluate.py](https://github.com/JizhiziLi/AIM/blob/master/core/evaluate.py); the connectivity implementation uses OpenCV SAUF with row-major tie breaking and omits the unused distance map. Its output was cross-checked against an independent SciPy label implementation on 15 random arrays and flat-alpha edge cases. Float64 summation reduces accumulation error. This is our measured evaluation, not an externally certified leaderboard submission.

| Mode | SAD ↓ | MSE ↓ | MAD ↓ | Partial-alpha MAE ↓ | Gradient ↓ | Connectivity ↓ | IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Selected | 27.1802 | 0.009006 | 0.016271 | 0.215260 | 37.5678 | 27.0008 | 0.935125 |
| Luminance refinement | 26.1377 | 0.007999 | 0.015657 | 0.174401 | — | — | 0.940354 |
| Native consensus | 26.5093 | 0.008624 | 0.015882 | 0.201311 | — | — | 0.936614 |
| Consensus + refinement | 25.6332 | 0.007782 | 0.015367 | 0.166280 | 21.3949 | 25.2643 | 0.941634 |

Combined processing reduces MAD by 5.56%, partial-alpha MAE by 22.75%, gradient error by 43.05%, and connectivity error by 6.43%; 413/500 images improve in whole-image MAE and 87 worsen. The full set includes the earlier development/holdout subsets and is not an independent holdout. Results for all 52 overlapping images match those earlier evaluations exactly in MAD. The classifier-selected output from the all-head path and the selected-only production path matched bit-for-bit on every image (both forwards independently evaluated). The existing optional settings remain opt-in.

| Category | Count | Selected IoU | Consensus + refinement IoU | Selected MAD | Combined MAD |
|---|---:|---:|---:|---:|---:|
| Animal | 200 | 0.9760 | 0.9800 | 0.008792 | 0.007899 |
| Portrait | 100 | 0.9763 | 0.9808 | 0.008587 | 0.007809 |
| Plant | 75 | 0.9379 | 0.9498 | 0.017775 | 0.016094 |
| Furniture | 45 | 0.9622 | 0.9718 | 0.005687 | 0.006210 |
| Toy | 36 | 0.9598 | 0.9645 | 0.015573 | 0.014698 |
| Transparent | 34 | 0.4920 | 0.5061 | 0.097432 | 0.095656 |
| Fruit | 10 | 0.9802 | 0.9840 | 0.005619 | 0.005461 |

Transparent interiors remain a model limitation; furniture MAD regresses despite better thresholded IoU. On the authors' NS (non-salient) 33-image slice, IoU is 0.6093 to 0.6302; on STM (transparent/meticulous) 43 images it is 0.8005 to 0.8143; on SO (salient opaque) 424 images it is 0.9741 to 0.9788.

Reproduce with `python tests/bench_aim_full.py research/aim500-original.parquet --report research/aim-full.json` (evaluation-only scipy and pyarrow dependencies). The script verifies the dataset checksum and checkpoints results by index; `--limit` bounds new images per invocation. [Per-image measurements](benchmarks/aim-full-20261204.json). Raw benchmark predictions and dataset download are not kept.

### Encoder residual/projection fusion screening

Fold per-channel layer scale into the output projection weights and bias, then use addmm to combine the projection with the residual. Tested attention, MLP and both, FP16/FP32, on two retained Muse inputs. This changes floating-point rounding, not the architecture. During a lower-contention interval FP16 both-fused medians were 286.4 versus 288.2 ms (~0.6%); FP32 best both-fused median 381.8 versus 384.5 ms (~0.7%). Other runs showed mixed timings under GPU contention; FP16 maximum pixel alpha error reached 0.03394. No reliable speed or quality benefit. Cached folded weights are retained in both timed paths, so absolute memory peaks in the experiment are not a production memory claim. None of the variants were adopted. See [paired measurements](benchmarks/residual-fusion-20261204.json) and `tests/bench_stages.py --variants fused_mlp_residual fused_attention_residual fused_both_residual`.

### Transparent-category resolution diagnostic

All 34 transparent-category AIM-500 images, original PNG alpha, FP16 low-memory, three native heads. The oracle chooses the lowest whole-image MAE head using the reference alpha (not a deployable method). Interior partial-alpha MAE measures pixels with reference alpha between 0.05 and 0.95 and at least 8 source pixels from the background.

| Grid | Selected IoU | Oracle IoU | Consensus + refinement IoU | Selected interior MAE | Median all-head + consensus | Peak MLX |
|---|---:|---:|---:|---:|---:|---:|
| 768 | 0.4903 | 0.4993 | 0.5069 | 0.3810 | 192 ms | 1.054 GB |
| 1024 | 0.4920 | 0.5036 | 0.5061 | 0.3864 | 337 ms | 1.418 GB |
| 1536 | 0.5030 | 0.5168 | 0.5140 | 0.3779 | 944 ms | 2.438 GB |

At 1024, even the oracle reduces whole-image MAE only from 0.097432 to 0.094299; 1536 oracle MAE is 0.093278. Larger grids and alternative native hypotheses do not reliably recover transparent interiors. This is evidence of a limitation of the tested checkpoint, not proof no other training or architecture could improve it. No test-set-dependent routing or default resolution change. [Per-image report](benchmarks/transparent-resolution-20261204.json), reproduced by `python tests/bench_transparent.py research/aim500-original.parquet --report research/transparent.json`.

### Packed all-head convolution

The first 3x3 convolutions of the three native heads are now evaluated as one 96-channel convolution in the normal square batch-1 all-head path. The final per-head 1x1 convolutions, classifier, model weights, selected-only path and low-memory/rectangular/multi-image paths remain unchanged. Packing is computed from the existing weights, with no checkpoint conversion or new parameters.

Paired synchronized timings on two retained Muse frames, actual production dispatch versus separate heads:

| Precision/grid | Separate median range | Packed median range | Separate / packed peak MLX |
|---|---:|---:|---:|
| FP16 1024 | 313.4–313.6 ms | 300.9 ms | 1.869 / 1.735 GB |
| FP32 1024 | 414.4–414.9 ms | 399.9–400.7 ms | 3.335 / 3.335 GB |
| FP16 1536 | 911.5 ms | 882.5–882.8 ms | 3.609 / 3.609 GB |

All three alpha masks and consensus were bit-identical in those comparisons, as well as all 34 transparent AIM-500 images at FP16 1024. Low-memory packing was rejected because peak allocation increased. These timings include all-head inference and consensus, not the default selected-only path. [Measurements](benchmarks/packed-heads-20261204.json); reproduce with `python tests/bench_packed_heads.py garden.mp4 cat.mp4 --production`.

### Metal System Trace

An Xcode Metal System Trace of 16 requested FP16 1024 selected-only forwards on M1 Max completed successfully. The target had 1185 active compute intervals; their union was 4.550 s over the 5.053 s span between the first and last compute intervals (90.05%). This includes startup/compilation and is not shader occupancy, FLOP utilization or bandwidth saturation. Standard Xcode template exposed zero GPU counter rows; shader timeline was disabled and no counter-set option was offered by the CLI recording options. Device allocation peak was 4.868 GB, including cached allocations, and is not the MLX allocator peak. [Trace summary](benchmarks/metal-trace-20261204.json). Raw trace contains unrelated system process metadata and is not redistributed. Reproduction: Xcode `xcrun xctrace record --template "Metal System Trace" --time-limit 8s --launch -- <venv-python> <inference-loop>`; export the `metal-gpu-intervals`, `metal-current-allocated-size` and GPU counter tables using `xctrace export --xpath`. Actual hardware counter saturation remains unverified.

### Fused source-resolution alpha reconstruction

The 1024px model grid is unchanged. For output images of at least four million pixels, a single Metal kernel now performs the existing vertical-then-horizontal bilinear interpolation, clamping and optional uint8 round-to-nearest conversion. The interpolation coordinates and arithmetic order match the original MLX implementation, with floating-point contraction disabled. Smaller outputs and CPU execution retain the original path. The float32 reconstruction used before optional edge refinement is also supported.

Two retained Muse frames, 1024px FP16 native alpha, reconstruction-only paired measurements including NumPy output transfer (M1 Max):

| Output | Original uint8 reconstruction | Fused uint8 reconstruction | Original / fused MLX peak |
|---|---:|---:|---:|
| 3840 × 2160 | 3.15–3.17 ms | 0.80–0.94 ms | 387 / 233 MB |
| 7680 × 4320 | 11.77–13.30 ms | 2.41–3.06 ms | 828 / 258 MB |
| 4320 × 7680 | 16.81–19.89 ms | 2.01–2.03 ms | 855 / 258 MB |

All tested float32 and uint8 arrays were bit-identical, including irregular dimensions and downsampling. Peak includes resident model allocations; this is a reconstruction-stage measurement, not a reduction of the overall inference peak. A row-striped alternative reduced memory but was slower and was not adopted. On one source frame resized to 8K, complete FP16 `predict_masks` latency without refinement was 329.3 to 317.2 ms (normal mode), or 340.1 to 329.8 ms (low-memory). FP32 on the other source was 423.3 to 411.4 ms. Whole-inference allocator peaks were unchanged. Optional refinement remains CPU dominated and did not show a consistent end-to-end speed gain. Timings exclude disk image encoding. Output source dimensions were increased by resampling an existing frame, not by changing model resolution.

FP16 normal/low-memory and FP32 end-to-end outputs match exactly, with and without refinement, at 720p, 4K and 8K. Four real Muse frames resized to 4K and processed through lossless FFV1 video output had identical decoded RGBA frame hashes. Synthetic arithmetic tests cover FP16/FP32, rectangular, one-pixel axes, equal axes, and rounding ties, plus CPU fallback. [Reconstruction measurements](benchmarks/output-resize-20261204.json), [end-to-end measurements](benchmarks/output-e2e-20261204.json). Reproduce with `python tests/bench_output_resize.py source.mp4` and `python tests/bench_output_e2e.py source.mp4`.

### Selected-head scheduling and video overhead

GPU-side dynamic gathering of the selected mask head's weights avoids the classifier-to-host synchronization, but provides no material latency gain and increases allocator peak: FP16 1024 square 1.594 to 1.802 GB, and 1536 square 2.552 to 3.760 GB. FP16/FP32 square, aspect and 1536 comparisons reproduced the reference masks exactly. Retain the host choice. [Paired measurements](benchmarks/gpu-select-20261204.json); reproduce via `python tests/bench_gpu_select.py garden.mp4 cat.mp4`.

A separate 12-frame sequential profiling run per retained 1280 × 720 Muse clip (first frame excluded from medians) measured decode/RGB conversion ~0.9 ms, preprocessing ~4.0–4.3 ms, forward ~288 ms, reconstruction ~0.8–0.9 ms, and RGBA packing ~0.6–0.7 ms. Lossless encoding is excluded from this breakdown. The measured pre/post overhead is small relative to inference; adding decode/preprocess overlap would have limited upside and has not been benchmarked as an asynchronous implementation. No threading changes were adopted.

### Sparse high-resolution edge refinement

The optional luminance-guided refinement now skips empty uncertainty bands. For sources of at least four million pixels, active 512-column tiles retain a two-radius halo in both axes, preserving the two box-filter stages and the original uncertainty gate. Stripes with at least 75% active tile coverage keep the full-width calculation to avoid a dense-workload regression. No change to the model, guidance, thresholds, or alpha quantization.

Paired timings for two retained Muse frames resized to the indicated dimensions, CPU refinement stage only, FP16 model alpha:

| Output | Previous refinement | Sparse refinement |
|---|---:|---:|
| 1280 × 720 | 7.47–7.70 ms | 7.30–7.55 ms |
| 3840 × 2160 | 99.3–104.1 ms | 50.8–52.4 ms |
| 7680 × 4320 | 494.6–503.9 ms | 180.2–184.9 ms |

Float32 and uint8 alpha outputs were bit-identical on these comparisons. Dense, flat, sparse, tile/stripe seam and image boundary tests also match. In isolated fresh processes on a synthetic 8K sparse mask, peak process RSS fell from ~603 MB to ~459 MB (includes inputs and Python runtime; not MLX peak). Fixed tiling alone slowed dense inputs by ~10–16%; adaptive fallback reduced that difference to about 2% or less in the stress experiment. No guarantee of a uniform speedup for all images.

Full FP16 mask API with refinement, including preprocessing, forward and output reconstruction but excluding disk encoding: 4K medians 665–679 ms before versus 571–604 ms after, 8K 1067–1103 ms before versus 764–798 ms after. Paired trials showed timing variability; the stage-only measurements are the more controlled comparison. All four full API comparisons were byte-identical. Sources are resampled existing Muse frames; this does not change the 1024 model grid. No new generated assets. [Refinement benchmark](benchmarks/sparse-refine-20261204.json), [dense/sparse stress](benchmarks/sparse-refine-adaptive-20261204.json), [RSS](benchmarks/sparse-refine-rss-20261204.json), [full API](benchmarks/sparse-refine-e2e-20261204.json). Reproduce the real-frame measurements with `python tests/bench_sparse_refine.py source.mp4` and add `--e2e` for complete mask API.

### Attention dispatch and public Metal counter capabilities

Using the actual projected and rotary-encoded Q/K/V from encoder blocks 1, 6 and 11 on a retained Muse frame (MLX 0.32.5, M1 Max), the standard SDPA kernel took about 7.13 ms per block at FP16 1024 and 33.6 ms at FP16 1536. FP32 1024 took about 10.3 ms. Contiguous Q/K/V or V, heads-as-batch, and splitting into groups of 1/2/3/4/6 heads were exact on these isolated inputs but did not consistently improve latency. Separating the five prefix queries changed FP16 results. Full inference comparisons on two Muse frames showed no reliable advantage and were affected by concurrent load; none of the dispatch variants are adopted. These are synchronized dispatch measurements, not hardware utilization counters. [Raw measurements](benchmarks/attention-dispatch-20261204.json). Reproduce with `python tests/bench_attention_dispatch.py source.mp4`; add `--full --modes head_batch value_contiguous prefix_split` for the complete model.

Direct query of the public Metal API (`MTLCreateSystemDefaultDevice().counterSets`) exposed only the timestamp set and GPUTimestamp on this host. Stage-boundary sampling is supported; dispatch/draw/blit-boundary sampling is not. This does not rule out private or other profiler capabilities, but the public counter query cannot establish shader occupancy, FLOP utilization or bandwidth saturation. [Capability report](benchmarks/metal-counter-capability-20261204.json).

### Sparse high-resolution foreground RGB correction

Optional foreground RGB decontamination now skips tiles where alpha is entirely zero or 255. The original correction, confidence gate and one-radius halo are retained. Active 512-column tiles are evaluated only for outputs of at least four million pixels; dense stripes retain the full-width path. Alpha is unchanged.

| Output | Previous RGB correction | Current correction |
|---|---:|---:|
| 1280 × 720 | 60–62 ms | 60–62 ms |
| 3840 × 2160 | 698–710 ms | 352–403 ms |
| 7680 × 4320 | 2855–2929 ms | 834–1248 ms |

Three paired trials on each of two retained Muse frames resampled to the indicated source dimensions; RGB values are bit-identical. Dense and seam-pattern 4K synthetic masks retain essentially the same runtime; flat and sparse masks benefit. New tests include uniform and textured backgrounds, dense masks, tile and stripe boundaries, and image edges.

Full FP16 RGBA image API with both alpha refinement and foreground color correction enabled, excluding disk encoding: 4K 1071–1079 to 716–775 ms; 8K 3442–3622 to 1534–1569 ms. All four comparisons were pixel-identical. These timings isolate the new color-correction change relative to the previously optimized alpha path; they do not change model input resolution or default inference speed. [Stage measurements](benchmarks/sparse-color-20261204.json), [full API](benchmarks/sparse-color-e2e-20261204.json). Reproduce the stage comparison with `python tests/bench_sparse_color.py source.mp4` and the synthetic comparison with `--stress`. No new generated assets were needed.

### Sustained video inference and bounded CPU/GPU overlap

Current FP16 1024-square streaming, 24 consecutive 720p Muse cat frames, excluding encoding (one batch warm-up; separate process per configuration):

| Batch | Normal fps | Normal MLX peak | Low-memory fps | Low-memory MLX peak |
|---|---:|---:|---:|---:|
| 1 | 3.37 | 1.596 GB | 3.22 | 1.223 GB |
| 2 | 3.42 | 2.402 GB | 3.32 | 1.826 GB |
| 4 | 3.40 | 4.380 GB | 3.24 | 3.437 GB |

Batch 2 matched batch 1's uint8 alpha hashes in all 24 frames within each respective memory mode. Batch 4 did not match hashes on these 24 frames; max absolute difference in total alpha sum was 802/876 (normal/low-memory), which is not a per-pixel error bound. Larger batches do not materially improve throughput on this hardware; batch 1 remains the default.

Sustained unbroken runs: normal batch 1, 120 frames at 3.393 fps, 1.596 GB MLX peak, 0.595 GB process peak RSS; low-memory batch 2, all 240 source frames at 3.365 fps, 1.826 GB MLX peak, 0.623 GB process peak RSS. At each frame output, active MLX bytes ranged 218–244 MB and 220–246 MB respectively; allocator cache separately ranged 4.239–4.264 GB and 5.978–6.073 GB. No growing trend observed in these finite runs. MLX active/peak/cache and process RSS are different measures, not additive totals. These clips are 5/10 seconds at source rate, not hours-long endurance certification and not realtime playback.

For video with optional RGB decontamination enabled and source size at least four million pixels, one bounded CPU output worker now processes final temporal alpha, color correction and pipe writing while the caller infers the next frame on the GPU. No MLX calls run on the output worker. A single outstanding task preserves order and bounds extra frame retention. Smaller outputs and videos without RGB correction stay serial. No changes to model weights, temporal semantics, or lossless encoder.

| 4K video, 8 frames | Serial | Overlap | Speedup |
|---|---:|---:|---:|
| Garden, FFV1, refinement + RGB | 6.34 s | 3.87 s | 1.64x |
| Cat, qtrle, refinement + temporal + RGB | 6.82 s | 4.45 s | 1.53x |

Both paired trials per clip included source decoding, inference, all enabled corrections, lossless encoding and encoder shutdown, excluding the subsequent verification decode. All eight decoded RGBA frame hashes matched for every repeat. Source clips were resampled from the existing Muse videos, not native 4K footage. MLX peak was unchanged (1.596 GB); fresh-process RSS comparison on the garden clip was 1.325 to 1.388 GB, about 62 MB higher, so overlap trades some CPU memory for latency. Results are specific to these high-quality options and not a default model speedup. Tests cover order, bounded overlap, worker error propagation, and worker shutdown. [Batch screening](benchmarks/video-batch-current-20261204.json), [120-frame normal](benchmarks/video-sustained-current-20261204.json), [240-frame low-memory](benchmarks/video-sustained-low-20261204.json), [overlap](benchmarks/video-overlap-20261204.json), [RSS](benchmarks/video-overlap-rss-20261204.json). Reproduce with `python tests/bench_sustained_video.py source.mp4 --frames 240 --report research/video.json` and `python tests/bench_video_overlap.py source.mp4 --frames 8`; use `--temporal --codec mov` for the second overlap protocol.

### Interactive results gallery

[Open the interactive gallery](https://kikutadev.github.io/ben3-mlx/) · [Performance and quality](https://kikutadev.github.io/ben3-mlx/performance.html). Ten original AI-generated examples (six ChatGPT stills via ego and four frames from two Muse clips), led by four anime character illustrations, actual FP16 1024-grid consensus + refinement + RGB correction, aligned before/after slider, lossless alpha WebP downloads and selectable preview backgrounds. Generated examples are qualitative, not ground truth. Gallery assets are published in `docs/assets`; reproduce from the retained original sources with `python tools/build_gallery.py`.
