"""Paired exact-inference experiment: pointwise NHWC convolution vs GEMM."""
import argparse
import io
import json
import statistics
import subprocess
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from ben3_mlx import BEN3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="+", help="Video clips or still images")
    p.add_argument("--seconds", type=float, default=3)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--low-memory", action="store_true")
    p.add_argument("--aspect", action="store_true")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--all-heads", action="store_true")
    p.add_argument("--force-gemm", action="store_true", help="Reproduce experimental low-memory dispatch")
    a = p.parse_args()
    from ben3_mlx.model import Pointwise
    original = nn.Conv2d.__call__
    gemm = Pointwise.__call__

    m = BEN3("weights/ben3.safetensors", precision=a.precision,
             low_memory=a.low_memory, aspect=a.aspect)
    if a.force_gemm:
        for _, module in m.model.named_modules():
            if isinstance(module, Pointwise):
                module.use_gemm = True
    results = []
    try:
        for video in a.video:
            from pathlib import Path
            if Path(video).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                source = video
            else:
                raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(a.seconds),
                    "-i", video, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
                source = io.BytesIO(raw)
            with Image.open(source) as im:
                x = m.preprocess([im]*a.batch)
            mx.eval(x)

            def run(fn):
                Pointwise.__call__ = fn
                start = time.perf_counter()
                y = m.forward_hypotheses(x)[0] if a.all_heads else m.forward(x)
                mx.eval(y)
                return y, time.perf_counter() - start

            ref, cold_base = run(original)
            alt, cold_gemm = run(gemm)
            ref, alt = np.array(ref, dtype=np.float32), np.array(alt, dtype=np.float32)
            diff = np.abs(ref - alt)
            edge = (ref > .05) & (ref < .95)
            assert np.isfinite(alt).all()
            times = {"base": [], "gemm": []}
            peaks = {"base": [], "gemm": []}
            for i in range(a.repeat):
                pair = [("base", original), ("gemm", gemm)]
                if i % 2:
                    pair.reverse()
                for name, fn in pair:
                    mx.reset_peak_memory()
                    y, elapsed = run(fn)
                    times[name].append(elapsed)
                    peaks[name].append(mx.get_peak_memory())
                    del y
            results.append(dict(video=video, frame_seconds=a.seconds, cold_s=[cold_base,cold_gemm],
                times_s=times, medians_s={k:statistics.median(v) for k,v in times.items()},
                peak_bytes=peaks, mae=float(diff.mean()), max_error=float(diff.max()),
                partial_mae=float(diff[edge].mean()) if edge.any() else None,
                iou=float(np.logical_and(ref>.5,alt>.5).sum()/max(1,np.logical_or(ref>.5,alt>.5).sum()))))
    finally:
        Pointwise.__call__ = gemm
    print(json.dumps(dict(precision=a.precision, low_memory=a.low_memory, aspect=a.aspect, batch=a.batch, all_heads=a.all_heads, force_gemm=a.force_gemm, results=results), indent=2))


if __name__ == "__main__":
    main()
