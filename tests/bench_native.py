"""Repeated synchronized native inference, with allocator peak and soft alpha parity."""
import argparse,json,time,statistics
from pathlib import Path
import mlx.core as mx
import numpy as np
from PIL import Image
from ben3_mlx import BEN3

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weights",default="weights/ben3.safetensors")
    p.add_argument("--image",required=True)
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--precision",default="fp16",choices=["fp16","fp32"])
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--repeat",type=int,default=5)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    m=BEN3(a.weights,a.size,a.precision)
    with Image.open(a.image) as im: x=m.preprocess([im]*a.batch)
    mx.eval(x)
    def run():
        start=time.perf_counter()
        out=m.forward(x)
        mx.eval(out)
        return out,time.perf_counter()-start
    for _ in range(2): run()
    mx.clear_cache()
    mx.reset_peak_memory()
    times=[]
    for _ in range(a.repeat):
        y,t=run()
        times.append(t)
    arr=np.array(y,dtype=np.float32)
    assert np.isfinite(arr).all()
    r=dict(size=a.size,batch=a.batch,precision=a.precision,median_s=statistics.median(times),min_s=min(times),max_s=max(times),times_s=times,peak_bytes=mx.get_peak_memory(),active_bytes=mx.get_active_memory())
    if a.baseline:
        ref=np.load(a.baseline)
        delta=np.abs(ref-arr)
        union=np.logical_or(ref>.5,arr>.5).sum()
        r.update(mae=float(delta.mean()),max_error=float(delta.max()),iou=float(np.logical_and(ref>.5,arr>.5).sum()/max(union,1)))
    if a.save: np.save(a.save,arr)
    print(json.dumps(r))
if __name__=="__main__": main()
