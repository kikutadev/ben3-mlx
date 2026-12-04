"""End-to-end source image reconstruction with production and reference paths."""
import argparse,json,time,statistics
import mlx.core as mx
import numpy as np
from PIL import Image
import ben3_mlx
from ben3_mlx import BEN3
from bench_stages import load
from bench_output_resize import full

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--precision",default="fp16",choices=["fp16","fp32"])
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--low-memory",action="store_true")
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",precision=a.precision,low_memory=a.low_memory)
    prod=ben3_mlx.reconstruct_alpha
    results=[]
    try:
        with load(a.source,3) as im:original=im.convert("RGB")
        for size in [(1280,720),(3840,2160),(7680,4320)]:
            source=original.resize(size,Image.Resampling.LANCZOS)
            for refine in (False,True):
                m.refine_edges=refine
                def run(fn):
                    ben3_mlx.reconstruct_alpha=fn
                    mx.reset_peak_memory();mx.synchronize();t=time.perf_counter()
                    out=m.predict_masks([source])[0];mx.synchronize()
                    return out,time.perf_counter()-t,mx.get_peak_memory()
                ref,_,_=run(full);alt,_,_=run(prod)
                equal=bool(np.array_equal(ref,alt));del ref,alt
                times={"base":[],"prod":[]};peaks={"base":[],"prod":[]}
                for i in range(a.repeat):
                    pair=[("base",full),("prod",prod)]
                    if i%2:pair.reverse()
                    for k,fn in pair:
                        out,t,peak=run(fn);del out
                        times[k].append(t);peaks[k].append(peak)
                results.append(dict(size=size,refine=refine,equal=equal,times_s=times,peaks_bytes=peaks,median_s={k:statistics.median(v) for k,v in times.items()}))
    finally:ben3_mlx.reconstruct_alpha=prod
    print(json.dumps(dict(source=a.source,precision=a.precision,low_memory=a.low_memory,rows=results),indent=2))
if __name__=="__main__":main()
