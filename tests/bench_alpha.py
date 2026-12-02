"""Full-resolution alpha-matting evaluation, with no binary-label conversion.

Manifest: [{"image": "input.jpg", "mask": "alpha.png", "name": "..."}].
The dataset viewer may serve JPEG-reencoded labels: this is a subset study,
not the canonical lossless AIM-500 benchmark.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import mlx.core as mx
from ben3_mlx import BEN3
from ben3_mlx.model import resize
from ben3_mlx.refine import refine_alpha


def metrics(a,g):
    d=np.abs(a-g)
    soft=(g>.01)&(g<.99)
    a1,g1=a>.5,g>.5
    union=(a1|g1).sum()
    return dict(mae=float(d.mean()),mse=float(((a-g)**2).mean()),
                soft_mae=float(d[soft].mean()) if soft.any() else None,
                soft_fraction=float(soft.mean()),
                iou=float((a1&g1).sum()/union) if union else 1.0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--low-memory",action="store_true")
    p.add_argument("--flip-ensemble",action="store_true")
    args=p.parse_args()
    model=BEN3(args.weights,precision="fp16",low_memory=args.low_memory,flip_ensemble=args.flip_ensemble)
    rows=[]
    for row in json.loads(args.manifest.read_text()):
        with Image.open(row["image"]) as im:
            im=ImageOps.exif_transpose(im).convert("RGB")
            rgb=np.asarray(im)
            w,h=im.size
            x=model.preprocess([im]);mx.eval(x)
        with Image.open(row["mask"]) as im:
            if im.size!=(w,h):raise ValueError("mask size mismatch")
            g=np.asarray(im.convert("L"),dtype=np.float32)/255
            mask_format=im.format
        mx.reset_peak_memory()
        t=time.perf_counter()
        z=model.forward(x)
        a=np.array(mx.clip(resize(z.astype(mx.float32),(h,w)),0,1))[0,:,:,0]
        seconds=time.perf_counter()-t
        assert np.isfinite(a).all()
        t=time.perf_counter()
        b=refine_alpha(rgb,a)
        refinement_seconds=time.perf_counter()-t
        assert np.isfinite(b).all()
        # Measure the same 8-bit output representation as the public PNG API.
        a=np.rint(a*255)/255
        b=np.rint(b*255)/255
        result={k:row[k] for k in ("name","offset","category","type") if k in row}
        result.update(width=w,height=h,mask_format=mask_format,forward_and_resize_s=seconds,
                      refinement_s=refinement_seconds,mlx_peak_bytes=mx.get_peak_memory(),
                      base=metrics(a,g),refined=metrics(b,g))
        rows.append(result)
        print(json.dumps(result),flush=True)
        args.report.write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
