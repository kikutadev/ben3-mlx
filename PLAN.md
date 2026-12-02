# BEN3 MLX port
Goal: standalone native Apple Silicon inference (no torch or transformers at runtime), MIT source code, upstream weights downloaded separately under their original terms.
Completion: strict weight mapping; FP32 numerical parity against pinned upstream on representative images, FP16 quality and latency/memory benchmark, CLI and Python API, documented limitations, tests and public release after review.
Steps: pin upstream and inspect architecture/license; implement encoder and decoder, preprocessing and inference; verify weights and compare real outputs; optimize; review and publish.

## Current state
- Pinned upstream 852e1a702beec9ab1d2fed2f09c9e36899f14c4e; official and converted FP32 tensors identical (371/371).
- Native encoder/decoder, image and bounded batch API, CLI, tests and initial FP32/FP16 parity implemented. Fixed FP16 pooling overflow. See README for measured results.
- The separately released FP16 checkpoint matched the FP32 cast exactly (371/371); automatic download, native-only inference, CLI and visual compositing passed in a clean environment.
- Next: test broader images (photos, hair, translucent objects, line art) and video frame consistency; MPS comparison, repeated benchmark, release review. Publish only after these gates and source/weight license review.

## Performance and quality frontier
- Establish repeated same-environment baseline, with peak allocator memory, single-image latency and batch throughput (not CPU-only speedup).
- Evaluate exact architectural optimizations: evaluate only chosen hypothesis; move linear projection before resize; fuse inference batch norm; avoid large interpolation intermediates. Retain only changes validated for numerical and visual parity.
- Compare FP32, FP16 and lower resolution/quantization separately; do not trade away boundary quality by default. Compare to MPS where supported.
