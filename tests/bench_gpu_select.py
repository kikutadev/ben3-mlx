"""GPU-side selected head versus host index synchronization."""
import argparse,json,statistics,time
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from ben3_mlx import BEN3
from bench_stages import load

def gpu_selected(self,x,size,indices):
    if self.stripe_rows or x.shape[0]!=1:
        raise ValueError("experimental path only supports unstriped batch one")
    x=self.features(x,size)
    idx=indices[0]
    def gather(layer,attr):
        return mx.take(mx.stack([getattr(h[layer],attr) for h in self.mask_heads]),idx,axis=0)
    z=nn.relu(mx.conv2d(x,gather(0,"weight"),padding=1)+gather(0,"bias"))
    w,b=gather(2,"weight"),gather(2,"bias")
    if x.shape[1]==x.shape[2]:
        return z@w[:,0,0,:].T+b
    return mx.conv2d(z,w)+b

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs="+")
    p.add_argument("--precision",default="fp16",choices=["fp16","fp32"])
    p.add_argument("--repeat",type=int,default=5)
    p.add_argument("--aspect",action="store_true")
    p.add_argument("--size",type=int,default=1024)
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",image_size=a.size,precision=a.precision,aspect=a.aspect)
    cls=type(m.model.seg_head.mask_head);original=cls.selected
    rows=[]
    try:
        for path in a.inputs:
            with load(path,3) as im:x=m.preprocess([im])
            mx.eval(x)
            def run(fn):
                cls.selected=fn
                mx.reset_peak_memory();mx.synchronize();t=time.perf_counter()
                z=m.forward(x);mx.eval(z);mx.synchronize()
                return z,time.perf_counter()-t,mx.get_peak_memory()
            ref,_,_=run(original);alt,_,_=run(gpu_selected)
            ref,alt=np.array(ref,dtype=np.float32),np.array(alt,dtype=np.float32)
            times={"base":[],"gpu":[]};peaks={"base":[],"gpu":[]}
            for i in range(a.repeat):
                pair=[("base",original),("gpu",gpu_selected)]
                if i%2:pair.reverse()
                for k,fn in pair:
                    z,t,peak=run(fn);del z
                    times[k].append(t);peaks[k].append(peak)
            rows.append(dict(input=path,mae=float(np.abs(ref-alt).mean()),max_error=float(np.abs(ref-alt).max()),
                iou=float(np.logical_and(ref>.5,alt>.5).sum()/max(1,np.logical_or(ref>.5,alt>.5).sum())),
                times_s=times,peaks_bytes=peaks,median_s={k:statistics.median(v) for k,v in times.items()}))
    finally:cls.selected=original
    print(json.dumps(dict(precision=a.precision,size=a.size,aspect=a.aspect,rows=rows),indent=2))
if __name__=="__main__":main()
