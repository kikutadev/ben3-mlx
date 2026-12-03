"""Paired evaluation of native agreement-gated hypothesis ensemble."""
import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.refine import refine_alpha


def metrics(a,g):
    d=np.abs(a-g)
    band=(g>.01)&(g<.99)
    union=((a>.5)|(g>.5)).sum()
    return dict(mae=float(d.mean()),soft_mae=float(d[band].mean()) if band.any() else None,
                iou=float(((a>.5)&(g>.5)).sum()/union) if union else 1.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--repeat",type=int,default=2)
    a=p.parse_args()
    if a.repeat<1:p.error("repeat must be positive")
    m=BEN3(precision="fp16",low_memory=True)
    rows=[]
    for i,row in enumerate(json.loads(a.manifest.read_text())):
        with Image.open(row["image"]) as src:
            im=src.convert("RGB")
        with Image.open(row["mask"]) as mask:
            assert im.size==mask.size
            g=np.asarray(mask.convert("L"),dtype=np.float32)/255
            fmt=mask.format
        rgb=np.asarray(im)
        r={k:row[k] for k in ("offset","category","type") if k in row}
        r["mask_format"]=fmt
        for use in ((False,True) if i%2==0 else (True,False)):
            m.hypothesis_ensemble=use
            m.predict_masks([im])
            mx.clear_cache();mx.reset_peak_memory()
            ts=[]
            for _ in range(a.repeat):
                t=time.perf_counter()
                pred=m.predict_masks([im])[0].astype(np.float32)/255
                ts.append(time.perf_counter()-t)
            key="ensemble" if use else "base"
            r[key]=dict(**metrics(pred,g),seconds=statistics.median(ts),peak=mx.get_peak_memory())
            r[key+"_refined"]=metrics(refine_alpha(rgb,pred),g)
        rows.append(r)
        print(r["offset"],round(r["base"]["mae"],5),round(r["ensemble"]["mae"],5),flush=True)
        a.report.write_text(json.dumps(rows,indent=2)+"\n")
        mx.clear_cache()
    for k in ("base","ensemble","base_refined","ensemble_refined"):
        print(k,{j:statistics.mean(r[k][j] for r in rows if r[k][j] is not None) for j in ("mae","soft_mae","iou")})
    for k in ("base","ensemble"):
        print(k,"latency",statistics.median(r[k]["seconds"] for r in rows),"peak",max(r[k]["peak"] for r in rows))
    del m
    mx.clear_cache()

if __name__=="__main__":main()
