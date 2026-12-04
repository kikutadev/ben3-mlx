"""Experimental packed first convolution for the three native mask heads."""
import argparse, json, statistics, time
import mlx.core as mx
import numpy as np
from ben3_mlx import BEN3, consensus_alpha
from bench_stages import load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs="+")
    p.add_argument("--precision",default="fp16",choices=["fp16","fp32"])
    p.add_argument("--low-memory",action="store_true")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--production",action="store_true",help="Compare the actual production dispatch against separate heads")
    p.add_argument("--repeat",type=int,default=4)
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",image_size=a.size,precision=a.precision,low_memory=a.low_memory,hypothesis_ensemble=True)
    head=m.model.seg_head.mask_head
    cls=type(head)
    production=cls._all
    def original(self,x,size):
        return self._all_separate(self.features(x,size))
    weights=mx.concatenate([h[0].weight for h in head.mask_heads],axis=0)
    biases=mx.concatenate([h[0].bias for h in head.mask_heads],axis=0)
    mx.eval(weights,biases)
    def packed(self,x,size):
        x=self.features(x,size)
        z=mx.maximum(mx.conv2d(x,weights,padding=1)+biases,0)
        return mx.concatenate([h[2](z[...,i*32:(i+1)*32]) for i,h in enumerate(self.mask_heads)],axis=-1)
    if a.production:packed=production
    rows=[]
    try:
        for path in a.inputs:
            with load(path,3) as im:x=m.preprocess([im])
            mx.eval(x)
            def run(fn):
                cls._all=fn
                mx.reset_peak_memory();mx.synchronize()
                t=time.perf_counter();z,logits=m.forward_hypotheses(x);c=consensus_alpha(z,logits)
                mx.eval(z,logits,c);mx.synchronize()
                return z,c,time.perf_counter()-t,mx.get_peak_memory()
            ref,refc,_,_=run(original)
            ref,refc=np.array(ref,dtype=np.float32),np.array(refc,dtype=np.float32)
            alt,altc,_,_=run(packed)
            alt,altc=np.array(alt,dtype=np.float32),np.array(altc,dtype=np.float32)
            times={"base":[],"packed":[]};peaks={"base":[],"packed":[]}
            for i in range(a.repeat):
                pairs=[("base",original),("packed",packed)]
                if i%2:pairs.reverse()
                for k,fn in pairs:
                    z,c,t,peak=run(fn);del z,c
                    times[k].append(t);peaks[k].append(peak)
            rows.append(dict(input=path,times_s=times,peaks_bytes=peaks,median_s={k:statistics.median(v) for k,v in times.items()},
                all_head_mae=float(np.abs(ref-alt).mean()),all_head_max=float(np.abs(ref-alt).max()),
                consensus_mae=float(np.abs(refc-altc).mean()),consensus_max=float(np.abs(refc-altc).max()),
                consensus_iou=float(np.logical_and(refc>.5,altc>.5).sum()/max(1,np.logical_or(refc>.5,altc>.5).sum()))))
    finally:cls._all=production
    print(json.dumps(dict(precision=a.precision,low_memory=a.low_memory,size=a.size,production=a.production,rows=rows),indent=2))
if __name__=="__main__":main()
