"""Evaluate RGB decontamination with known compositing colors and alpha."""
import argparse,json,time
from pathlib import Path
import cv2
import numpy as np
from ben3_mlx.decontaminate import decontaminate_rgb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    h,w=384,512
    y,x=np.mgrid[:h,:w].astype(np.float32)
    rng=np.random.default_rng(98)
    masks={
        "soft-disc":np.clip((140-np.hypot(x-256,y-192))/8,0,1),
        "fine-strands":np.clip((130-np.hypot(x-256,y-192))/4,0,1)*(.6+.4*np.sin(x*1.8)**2),
        "translucent-scarf":np.clip((90-np.abs(y-190-30*np.sin(x/60)))/6,0,1)*.42,
        "thin-fibers":np.clip((5-np.abs(y-190-45*np.sin(x/18)))/3,0,1)
    }
    fg=np.stack([.75+.1*np.sin(x/38),.27+.1*np.cos(y/39),.43+.1*np.sin(y/31)],-1)
    backgrounds={
      "smooth":np.stack([.15+.08*np.cos(y/30),.64+.13*np.sin(x/50),.27+.12*np.cos(x/45)],-1),
      "textured":np.clip(rng.random((h,w,3),dtype=np.float32)*.6+.2,0,1),
      "contrast":np.where((x[:,:,None]<256),np.array([.12,.7,.2]),np.array([.8,.2,.65]))*np.ones((h,w,3))
    }
    rows=[]
    for name,a in masks.items():
        for bn,bg in backgrounds.items():
            rgb=np.rint(np.clip(fg*a[:,:,None]+bg*(1-a[:,:,None]),0,1)*255).astype(np.uint8)
            for mode,alpha in [("exact",a),("blurred",cv2.GaussianBlur(a,(7,7),1.5)),("shifted",np.roll(a,2,axis=1))]:
                mask=np.rint(alpha*255).astype(np.uint8)
                t=time.perf_counter()
                z=decontaminate_rgb(rgb,mask)
                elapsed=time.perf_counter()-t
                # Composite over a novel gray background, compare to true composite.
                aa=mask.astype(np.float32)[:,:,None]/255
                truth=fg*a[:,:,None]+.5*(1-a[:,:,None])
                def mae(v):return float(np.abs(v.astype(np.float32)/255*aa+.5*(1-aa)-truth).mean())
                rows.append(dict(shape=name,background=bn,alpha=mode,base=mae(rgb),corrected=mae(z),seconds=elapsed))
    args.report.write_text(json.dumps(rows,indent=2)+"\n")
    for mode in ("exact","blurred","shifted"):
        r=[x for x in rows if x["alpha"]==mode]
        print(mode,len(r),"improved",sum(x["corrected"]<x["base"] for x in r),"mean base",np.mean([x["base"] for x in r]),"corrected",np.mean([x["corrected"] for x in r]),"worst regression",max(x["corrected"]-x["base"] for x in r))
if __name__=="__main__":main()
