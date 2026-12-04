"""Source-resolution alpha reconstruction experiments, separate from model inference."""
import argparse,json,statistics,time
import mlx.core as mx
import numpy as np
from ben3_mlx import BEN3
from ben3_mlx.model import resize
from bench_stages import load

def full(mask,size,quantize):
    alpha=mx.clip(resize(mask[None].astype(mx.float32),size),0,1)[0,:,:,0]
    return np.array(mx.round(alpha*255).astype(mx.uint8) if quantize else alpha)

def striped(mask,size,quantize,rows=256):
    h,w=mask.shape[:2];oh,ow=size
    x=mask[None].astype(mx.float32)
    out=np.empty(size,np.uint8 if quantize else np.float32)
    coord=mx.clip((mx.arange(oh,dtype=mx.float32)+.5)*h/oh-.5,0,h-1)
    lo=mx.floor(coord).astype(mx.int32);hi=mx.minimum(lo+1,h-1)
    t=(coord-lo).reshape(1,oh,1,1)
    mx.eval(lo,hi,t,x)
    for start in range(0,oh,rows):
        end=min(oh,start+rows)
        if oh==h:
            z=x[:,start:end]
        else:
            a=mx.take(x,lo[start:end],axis=1)
            b=mx.take(x,hi[start:end],axis=1)
            z=a+(b-a)*t[:,start:end]
        alpha=mx.clip(resize(z,(end-start,ow)),0,1)[0,:,:,0]
        out[start:end]=np.array(mx.round(alpha*255).astype(mx.uint8) if quantize else alpha)
    return out

from ben3_mlx.output import _fused_alpha as fused

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--repeat",type=int,default=3)
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",precision="fp16")
    with load(a.input,3) as im:x=m.preprocess([im])
    z=m.forward(x)[0];mx.eval(z)
    results=[]
    for size in [(720,1280),(2160,3840),(4320,7680),(7680,4320),(4321,7653)]:
        for quantize in (True,False):
            ref=full(z,size,quantize);alt=striped(z,size,quantize)
            fast=fused(z,size,quantize);fused_error=float(np.max(np.abs(ref.astype(np.float32)-fast.astype(np.float32))));del fast
            delta=float(np.max(np.abs(ref.astype(np.float32)-alt.astype(np.float32))))
            del ref,alt
            times={"full":[],"striped":[],"fused":[]};peaks={"full":[],"striped":[],"fused":[]}
            for i in range(a.repeat):
                pair=[("full",full),("striped",striped),("fused",fused)]
                if i%2:pair.reverse()
                for k,fn in pair:
                    mx.reset_peak_memory();mx.synchronize();t=time.perf_counter()
                    out=fn(z,size,quantize);mx.synchronize()
                    times[k].append(time.perf_counter()-t);peaks[k].append(mx.get_peak_memory());del out
            results.append(dict(size=size,quantize=quantize,max_error=delta,fused_error=fused_error,times_s=times,peaks_bytes=peaks,
                median_s={k:statistics.median(v) for k,v in times.items()}))
    print(json.dumps(results,indent=2))
if __name__=="__main__":main()
