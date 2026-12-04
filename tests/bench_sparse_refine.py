"""Paired benchmark for sparse guided refinement on source-resolution masks."""
import argparse,json,time,statistics
import cv2
import mlx.core as mx
import numpy as np
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.output import reconstruct_alpha
from ben3_mlx.refine import refine_alpha
from bench_stages import load

def reference_refine(rgb, alpha):
    """Return a float32 alpha with local luminance-guided boundary refinement.

    RGB is uint8 HWC; alpha is float32 HW in [0, 1].  A two-radius halo
    makes the stripe-local box filters equivalent to a full-image filter.
    The confident interior/exterior is left unchanged. This cannot recover
    a foreground object missed by the segmentation model.
    """
    h,w=alpha.shape
    if rgb.shape != (h,w,3):
        raise ValueError("RGB and alpha shapes must agree")
    r=max(2,round(max(w,h)/512))
    window=(2*r+1,2*r+1)
    out=np.empty((h,w),dtype=np.float32)
    # Bound the working set for high-resolution sources.
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-2*r)
        hi=min(h,end+2*r)
        p=alpha[lo:hi]
        guide=cv2.cvtColor(rgb[lo:hi],cv2.COLOR_RGB2GRAY).astype(np.float32)/255
        def box(x):
            return cv2.boxFilter(x,-1,window,normalize=True,borderType=cv2.BORDER_REFLECT)
        mi,mp=box(guide),box(p)
        a=(box(guide*p)-mi*mp)/(np.maximum(box(guide*guide)-mi*mi,0)+.001)
        b=mp-a*mi
        q=np.clip(box(a)*guide+box(b),0,1)
        uncertain=((p>.02)&(p<.98)).astype(np.uint8)
        band=cv2.dilate(uncertain,None,iterations=r).astype(bool)
        s=slice(start-lo,end-lo)
        out[start:end]=np.where(band[s],q[s],p[s])
    return out


def sparse(rgb,alpha,tile=512,adaptive=False):
    h,w=alpha.shape
    r=max(2,round(max(w,h)/512))
    window=(2*r+1,2*r+1)
    out=alpha.copy()
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-2*r);hi=min(h,end+2*r)
        p=alpha[lo:hi]
        uncertain=((p>.02)&(p<.98)).astype(np.uint8)
        band=cv2.dilate(uncertain,None,iterations=r).astype(bool)
        s=slice(start-lo,end-lo)
        cols=np.flatnonzero(band[s].any(axis=0))
        if not cols.size:continue
        # A single stripe crop or bounded column tiles; preserve the two-radius halo.
        ranges=[(left,min(w,left+tile)) for left in range((int(cols[0])//tile)*tile,int(cols[-1])+1,tile)
                if band[s,left:min(w,left+tile)].any()]
        if adaptive and sum(right-left for left,right in ranges)>=.75*w:
            ranges=[(0,w)]
        for left,right in ranges:
            target=band[s,left:right]
            if not target.any():continue
            l=max(0,left-2*r);u=min(w,right+2*r)
            a0=p[:,l:u]
            guide=cv2.cvtColor(rgb[lo:hi,l:u],cv2.COLOR_RGB2GRAY).astype(np.float32)/255
            def box(x):return cv2.boxFilter(x,-1,window,normalize=True,borderType=cv2.BORDER_REFLECT)
            mi,mp=box(guide),box(a0)
            a=(box(guide*a0)-mi*mp)/(np.maximum(box(guide*guide)-mi*mi,0)+.001)
            b=mp-a*mi
            q=np.clip(box(a)*guide+box(b),0,1)
            dest=out[start:end,left:right]
            np.copyto(dest,q[s,left-l:right-l],where=target)
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("source");p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--e2e",action="store_true",help="Measure the complete refined-mask API instead")

    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",precision="fp16")
    with load(a.source,3) as im:source=im.convert("RGB")
    if a.e2e:
        import ben3_mlx
        m.refine_edges=True
        original=ben3_mlx.refine_alpha
        rows=[]
        try:
            for w,h in [(3840,2160),(7680,4320)]:
                im=source.resize((w,h),Image.Resampling.LANCZOS)
                def run(fn):
                    ben3_mlx.refine_alpha=fn
                    mx.synchronize();t=time.perf_counter()
                    z=m.predict_masks([im])[0];mx.synchronize()
                    return z,time.perf_counter()-t
                base,_=run(reference_refine);new,_=run(original)
                exact=bool(np.array_equal(base,new));del base,new
                times={"base":[],"new":[]}
                for i in range(a.repeat):
                    pair=[("base",reference_refine),("new",original)]
                    if i%2:pair.reverse()
                    for k,fn in pair:
                        z,t=run(fn);del z;times[k].append(t)
                rows.append(dict(input=a.source,size=[w,h],exact=exact,times_s=times,
                    median_s={k:statistics.median(v) for k,v in times.items()}))
        finally:
            ben3_mlx.refine_alpha=original
        print(json.dumps(rows,indent=2))
        return
    x=m.preprocess([source]);z=m.forward(x)[0];mx.eval(z)
    rows=[]
    for w,h in [(1280,720),(3840,2160),(7680,4320)]:
        rgb=np.asarray(source.resize((w,h),Image.Resampling.LANCZOS))
        alpha=reconstruct_alpha(z,(h,w),False)
        ref=reference_refine(rgb,alpha)
        for tile in (512,1024,2048,0,-1):
            fn=(lambda:refine_alpha(rgb,alpha)) if tile==-1 else (lambda:sparse(rgb,alpha,tile or 512,adaptive=tile==0))
            alt=fn();d=np.abs(ref-alt)
            diff=float(d.max());mae=float(d.mean())
            quant_diff=int(np.count_nonzero(np.rint(ref*255)!=np.rint(alt*255)))
            del alt,d
            times={"base":[],"sparse":[]}
            for i in range(a.repeat):
                pair=[("base",lambda:reference_refine(rgb,alpha)),("sparse",fn)]
                if i%2:pair.reverse()
                for k,func in pair:
                    t=time.perf_counter();o=func();times[k].append(time.perf_counter()-t);del o
            rows.append(dict(size=[w,h],tile=tile,max_error=diff,mae=mae,quant_diff=quant_diff,times_s=times,median_s={k:statistics.median(v) for k,v in times.items()}))
        del ref,rgb,alpha
    print(json.dumps(dict(source=a.source,rows=rows),indent=2))
if __name__=="__main__":main()
