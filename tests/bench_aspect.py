"""Paired aspect/square timing and source-resolution alpha metrics."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import mlx.core as mx
from ben3_mlx import BEN3
from ben3_mlx.model import resize
from ben3_mlx.refine import refine_alpha


def metrics(a,g):
    d=np.abs(a-g)
    band=(g>.01)&(g<.99)
    union=np.logical_or(a>.5,g>.5).sum()
    return dict(mae=float(d.mean()),soft_mae=float(d[band].mean()) if band.any() else None,
                iou=float(np.logical_and(a>.5,g>.5).sum()/union) if union else 1.0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--refine-edges",action="store_true",help="also measure original-resolution guided refinement")
    a=p.parse_args()
    if a.repeat<1:p.error("repeat must be positive")
    m=BEN3(precision="fp16")
    rows=[]
    for i,row in enumerate(json.loads(a.manifest.read_text())):
        with Image.open(row["image"]) as source:
            im=ImageOps.exif_transpose(source).convert("RGB")
        w,h=im.size
        with Image.open(row.get("mask",row.get("label"))) as mask:
            label_format=mask.format
            if mask.size!=(w,h):raise ValueError("mask size mismatch")
            g=np.asarray(mask.convert("L"),dtype=np.float32)/255
        if "label" in row:g=(g>.5).astype(np.float32)
        result={k:row[k] for k in ("name","offset","category","type","split") if k in row}
        result.update(source_shape=[h,w],label_format=label_format)
        # Alternate order across images to reduce systematic thermal bias.
        for aspect in ((False,True) if i%2==0 else (True,False)):
            m.aspect=aspect
            x=m.preprocess([im]);mx.eval(x)
            y=m.forward(x);mx.eval(y);del y
            mx.clear_cache();mx.reset_peak_memory()
            ts=[]
            for _ in range(a.repeat):
                t=time.perf_counter();y=m.forward(x);mx.eval(y);ts.append(time.perf_counter()-t)
            peak=mx.get_peak_memory()
            arr=np.array(resize(y.astype(mx.float32),(h,w)))[0,:,:,0]
            result["aspect" if aspect else "square"]=dict(shape=list(x.shape[1:3]),seconds=statistics.median(ts),peak=peak,**metrics(arr,g))
            if a.refine_edges:
                t=time.perf_counter()
                refined=refine_alpha(np.asarray(im),np.clip(arr,0,1))
                result["aspect_refined" if aspect else "square_refined"]=dict(refinement_s=time.perf_counter()-t,**metrics(refined,g))
        rows.append(result)
        print(json.dumps(result),flush=True)
        a.report.write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
