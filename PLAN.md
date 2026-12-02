# BEN3 MLX port
Goal: standalone native Apple Silicon inference (no torch or transformers at runtime), MIT source code, upstream weights downloaded separately under their original terms.
Completion: strict weight mapping; FP32 numerical parity against pinned upstream on representative images, FP16 quality and latency/memory benchmark, CLI and Python API, documented limitations, tests and public release after review.
Steps: pin upstream and inspect architecture/license; implement encoder and decoder, preprocessing and inference; verify weights and compare real outputs; optimize; review and publish.
