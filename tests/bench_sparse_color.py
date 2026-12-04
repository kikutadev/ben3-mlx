"""Compare sparse RGB correction to the original implementation."""
import argparse,json,statistics,time
import mlx.core as mx
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.output import reconstruct_alpha
from bench_stages import load
"""Conservative optional foreground RGB decontamination."""
import cv2
import numpy as np


def reference_decontaminate(rgb, alpha):
    """Estimate foreground color near soft-alpha boundaries.

    Assumes source RGB is a composite over an unknown background. Local
    confident background samples estimate its color. A regularized inverse
    composite avoids unstable division by small alpha. No alpha is changed.
    Areas with no nearby confident background are left unchanged.
    """
    h,w=alpha.shape
    if rgb.shape!=(h,w,3) or rgb.dtype!=np.uint8 or alpha.dtype!=np.uint8:
        raise ValueError("expected uint8 RGB HWC and alpha HW")
    r=min(64,max(4,round(max(h,w)/64)))
    out=np.empty_like(rgb)
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-r)
        hi=min(h,end+r)
        a=alpha[lo:hi].astype(np.float32)/255
        c=rgb[lo:hi].astype(np.float32)/255
        # Only near-transparent samples can act as background evidence.
        weight=np.clip((.08-a)/.08,0,1)
        def box(x):return cv2.boxFilter(x,-1,(2*r+1,2*r+1),normalize=True,borderType=cv2.BORDER_REFLECT)
        den=box(weight)
        bg=box(c*weight[:,:,None])/np.maximum(den[:,:,None],1e-6)
        second=box(c*c*weight[:,:,None])/np.maximum(den[:,:,None],1e-6)
        sigma=np.sqrt(np.maximum(second-bg*bg,0).mean(axis=-1))
        # A locally textured/multicolored background is ambiguous.
        confidence=np.clip((.12-sigma)/.06,0,1)
        aa=a[:,:,None]
        reg=.08
        estimate=(aa*(c-(1-aa)*bg)+reg*c)/(aa*aa+reg)
        strength=np.clip(den/.15,0,1)*np.clip((1-a)*4,0,1)
        strength*=np.clip(a/.05,0,1)*confidence
        q=c+strength[:,:,None]*np.clip(estimate-c,-.35,.35)
        s=slice(start-lo,end-lo)
        out[start:end]=np.rint(np.clip(q[s],0,1)*255).astype(np.uint8)
    return out

"""Conservative optional foreground RGB decontamination."""
import cv2
import numpy as np


from ben3_mlx.decontaminate import decontaminate_rgb as sparse_decontaminate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--stress",action="store_true")
    a=p.parse_args()
    rows=[]
    def bench(rgb,alpha,name):
        base=reference_decontaminate(rgb,alpha)
        new=sparse_decontaminate(rgb,alpha)
        diff=np.abs(base.astype(np.int16)-new.astype(np.int16))
        metrics=dict(max_error=int(diff.max()),changed_values=int(np.count_nonzero(diff)))
        del base,new,diff
        times={"base":[],"sparse":[]}
        for i in range(a.repeat):
            pair=[("base",reference_decontaminate),("sparse",sparse_decontaminate)]
            if i%2:pair.reverse()
            for k,fn in pair:
                t=time.perf_counter();out=fn(rgb,alpha);times[k].append(time.perf_counter()-t);del out
        rows.append(dict(case=name,size=[alpha.shape[1],alpha.shape[0]],**metrics,times_s=times,
                         median_s={k:statistics.median(v) for k,v in times.items()}))
    if a.stress:
        rng=np.random.default_rng(42)
        h,w=2160,3840
        rgb=rng.integers(0,256,(h,w,3),dtype=np.uint8)
        for case in ("flat","dense","sparse","seams"):
            alpha=np.zeros((h,w),np.uint8)
            if case=="dense":alpha=rng.integers(0,256,(h,w),dtype=np.uint8)
            elif case=="sparse":alpha[600:1200,1100:1700]=128
            elif case=="seams":alpha[::256,:]=80;alpha[:,::512]=160
            bench(rgb,alpha,case)
    else:
        m=BEN3("weights/ben3.safetensors",precision="fp16")
        with load(a.source,3) as im:source=im.convert("RGB")
        z=m.forward(m.preprocess([source]))[0];mx.eval(z)
        for w,h in [(1280,720),(3840,2160),(7680,4320)]:
            rgb=np.asarray(source.resize((w,h),Image.Resampling.LANCZOS))
            alpha=reconstruct_alpha(z,(h,w),True)
            bench(rgb,alpha,"real")
    print(json.dumps(dict(source=a.source,stress=a.stress,rows=rows),indent=2))
if __name__=="__main__":main()
