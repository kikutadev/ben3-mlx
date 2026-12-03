"""Paired low-memory mask-head schedule evaluation."""
import argparse
import json
import statistics
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.model import resize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--precision",choices=["fp16","fp32"],default="fp16")
    p.add_argument("--aspect",action="store_true")
    p.add_argument("--repeat",type=int,default=3)
    args=p.parse_args()
    if args.repeat<1:p.error("repeat must be positive")
    m=BEN3(precision=args.precision,low_memory=True,aspect=args.aspect)
    head=m.model.seg_head.mask_head
    rows=[]
    for i,row in enumerate(json.loads(args.manifest.read_text())):
        with Image.open(row["image"]) as im:
            x=m.preprocess([im])
        mx.eval(x)
        results={}
        arrays={}
        for n in ((0,256) if i%2==0 else (256,0)):
            head.stripe_rows=n
            y=m.forward(x);mx.eval(y);del y
            mx.clear_cache();mx.reset_peak_memory()
            ts=[]
            for _ in range(args.repeat):
                t=time.perf_counter();y=m.forward(x);mx.eval(y);ts.append(time.perf_counter()-t)
            results[str(n)]={"seconds":statistics.median(ts),"peak":mx.get_peak_memory()}
            arrays[n]=np.array(y,dtype=np.float32)
        a,b=arrays[0],arrays[256]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        delta=np.abs(a-b)
        band=(a>.01)&(a<.99)
        union=((a>.5)|(b>.5)).sum()
        r={k:row[k] for k in ("offset","category","type") if k in row}
        r.update(grid=list(x.shape[1:3]),modes=results,mae=float(delta.mean()),
                 max_error=float(delta.max()),edge_mae=float(delta[band].mean()) if band.any() else None,
                 iou=float(((a>.5)&(b>.5)).sum()/union) if union else 1.0)
        rows.append(r)
        print(json.dumps(r),flush=True)
        args.report.write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
