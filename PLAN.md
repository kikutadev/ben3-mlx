# BEN3 MLX

## Scope

Native Apple Silicon inference for the public BEN3 generator and original weights. Improve latency, throughput, memory and alpha quality without adding other models. Preserve default behavior; keep approximate methods and quality/speed tradeoffs opt-in. MIT implementation, upstream weight terms.

## Current status

- Native FP32/FP16 inference and Hugging Face checkpoints published; strict loading and numerical parity verified.
- Image/batch and streaming video APIs and CLI; lossless alpha output.
- Selected-mask execution, low-memory decoder and mask-head tiling, native attention and convolution optimizations, high-resolution alpha reconstruction and sparse edge/color correction.
- Optional mask consensus, boundary refinement, color correction, temporal stabilization and keyframe reuse.
- Matched MPS comparison, full AIM-500 evaluation and finite streaming benchmarks completed. Raw measurements and evaluation scripts are in `benchmarks/` and `tests/`.
- Public bilingual gallery with ten examples, transparent downloads, draggable comparison sliders and performance pages. README uses one full-width comparison image.

## Remaining validation

- Broader Apple Silicon devices, native 4K video and longer streaming runs.
- Independent difficult alpha and video quality cases, especially transparency and occlusion.
- Further native kernel optimization only where repeatable equivalent-quality gains are plausible.

Compare synchronized repeated measurements with equivalent inputs and weights. Report forward and end-to-end timings, allocator peak and process memory separately. Do not claim a theoretical hardware limit or real-time throughput without evidence.

## Public documentation

Keep README focused on installation, shipped features, representative measurements and licensing. Keep detailed measurements and reproduction scripts in their existing directories; superseded results and implementation history are available in Git history. Gallery captions should identify source models where established, resolution and downloadable output, not internal workflow or uncontrolled per-image timings. Preserve both languages and consistent performance values.
