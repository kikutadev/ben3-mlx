"""Streaming full-rate comparison of classifier selection and native mask consensus.

All-head inference is shared for the paired quality comparison; its measured
time is not the selected-head-only runtime. No reference alpha is implied.
"""
import argparse
import json
import statistics
import time
from pathlib import Path
import cv2
import mlx.core as mx
import numpy as np
from PIL import Image,ImageDraw
from ben3_mlx import BEN3,consensus_alpha
from ben3_mlx.model import resize
from ben3_mlx.refine import refine_alpha
from ben3_mlx.temporal import TemporalAlpha


def motion_delta(rgb,previous_rgb,alphas,previous_alphas,flow):
    """Downsampled, motion-aligned soft-alpha difference, not accuracy."""
    h,w=rgb.shape[:2]
    scale=min(1,512/max(h,w))
    size=(max(16,round(w*scale)),max(16,round(h*scale)))
    def gray(im):
        return cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),size,interpolation=cv2.INTER_AREA)
    cur,prev=gray(rgb),gray(previous_rgb)
    if np.abs(cur.astype(np.float32)-prev).mean()>35:return None
    f=flow.calc(cur,prev,None)
    b=flow.calc(prev,cur,None)
    y,x=np.mgrid[:size[1],:size[0]].astype(np.float32)
    X,Y=x+f[:,:,0],y+f[:,:,1]
    back=cv2.remap(b,X,Y,cv2.INTER_LINEAR)
    phot=cv2.remap(prev,X,Y,cv2.INTER_LINEAR)
    valid=(X>=0)&(X<size[0]-1)&(Y>=0)&(Y<size[1]-1)
    valid&=(np.linalg.norm(f+back,axis=-1)<1.5)&(np.abs(phot.astype(np.float32)-cur)<24)
    cur_base=cv2.resize(alphas["base"],size,interpolation=cv2.INTER_AREA)
    prev_base=cv2.resize(previous_alphas["base"],size,interpolation=cv2.INTER_AREA)
    old_base=cv2.remap(prev_base,X,Y,cv2.INTER_LINEAR)
    edge=((cur_base>.01)&(cur_base<.99))|((old_base>.01)&(old_base<.99))
    edge=cv2.dilate(edge.astype(np.uint8),None,iterations=2)>0
    valid&=edge
    if not valid.any():return None
    out={}
    for key,a in alphas.items():
        z=cv2.resize(a,size,interpolation=cv2.INTER_AREA)
        p=cv2.resize(previous_alphas[key],size,interpolation=cv2.INTER_AREA)
        p=cv2.remap(p,X,Y,cv2.INTER_LINEAR)
        out[key]=float(np.abs(z-p)[valid].mean())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--frames",type=int,default=240)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--contact",type=Path)
    a=p.parse_args()
    if a.frames<1 or a.start<0:p.error("invalid frame range")
    m=BEN3(precision="fp16",low_memory=True)
    cap=cv2.VideoCapture(str(a.video))
    if a.start:cap.set(cv2.CAP_PROP_POS_FRAMES,a.start)
    fps=cap.get(cv2.CAP_PROP_FPS)
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    ts=TemporalAlpha()
    previous_rgb=None;previous_alphas=None;rows=[];panels=[]
    marks=set(np.linspace(0,a.frames-1,min(a.frames,6),dtype=int))
    try:
        for i in range(a.frames):
            ok,bgr=cap.read()
            if not ok:break
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            h,w=rgb.shape[:2]
            t=time.perf_counter()
            x=m.preprocess([Image.fromarray(rgb)])
            masks,logits=m.forward_hypotheses(x)
            choice=int(mx.argmax(logits,axis=-1).item())
            z=consensus_alpha(masks,logits)
            base=np.array(resize(masks[:,:,:,choice:choice+1].astype(mx.float32),(h,w)))[0,:,:,0]
            ens=np.array(resize(z,(h,w)))[0,:,:,0]
            seconds=time.perf_counter()-t
            t=time.perf_counter()
            refined=refine_alpha(rgb,ens)
            smooth=ts.update(rgb,refined)
            extra=time.perf_counter()-t
            alphas=dict(base=base,ensemble=ens,refined=refined,temporal=smooth)
            d=np.abs(ens-base);u=((ens>.5)|(base>.5)).sum()
            row=dict(frame=i+a.start,choice=choice,seconds=seconds,post_seconds=extra,
                     peak=mx.get_peak_memory(),active=mx.get_active_memory(),
                     mae=float(d.mean()),max_error=float(d.max()),
                     iou=float(((ens>.5)&(base>.5)).sum()/u) if u else 1.,
                     foreground_fraction=float((base>.5).mean()))
            if previous_rgb is not None:
                row["motion_delta"]=motion_delta(rgb,previous_rgb,alphas,previous_alphas,flow)
            rows.append(row)
            previous_rgb,previous_alphas=rgb,alphas
            if i in marks and a.contact:
                cells=[Image.fromarray(rgb)]
                for k in ("base","ensemble","refined","temporal"):
                    rgba=Image.fromarray(rgb).convert("RGBA")
                    rgba.putalpha(Image.fromarray(np.rint(alphas[k]*255).astype(np.uint8)))
                    bg=Image.new("RGBA",rgba.size,(35,49,69,255));bg.alpha_composite(rgba)
                    cells.append(bg.convert("RGB"))
                for cell in cells:cell.thumbnail((256,180))
                panels.append((i+a.start,cells))
            if i%24==0:print("frame",i+a.start,"s",round(seconds,3),"IoU",round(row["iou"],5),"peak",row["peak"],flush=True)
            del x,masks,logits,z
            if (i+1)%24==0:
                mx.clear_cache()
                a.report.write_text(json.dumps(dict(fps=fps,rows=rows),indent=2)+"\n")
    finally:cap.release()
    if not rows:raise ValueError("No frames decoded")
    summary=dict(frames=len(rows),fps=fps,mean_iou=statistics.mean(r["iou"] for r in rows),
                 min_iou=min(r["iou"] for r in rows),mean_mae=statistics.mean(r["mae"] for r in rows),
                 max_mae=max(r["mae"] for r in rows),median_seconds=statistics.median(r["seconds"] for r in rows),
                 median_post_seconds=statistics.median(r["post_seconds"] for r in rows),
                 peak=max(r["peak"] for r in rows),
                 choices={str(i):sum(r["choice"]==i for r in rows) for i in range(3)})
    deltas=[r["motion_delta"] for r in rows if r.get("motion_delta") is not None]
    summary["motion_delta_pairs"]=len(deltas)
    summary["motion_delta_mean"]={k:statistics.mean(r[k] for r in deltas) for k in ("base","ensemble","refined","temporal")} if deltas else {}
    a.report.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n")
    print(json.dumps(summary),flush=True)
    if panels:
        sheet=Image.new("RGB",(1280,len(panels)*202),(20,20,20))
        draw=ImageDraw.Draw(sheet)
        for i,(frame,cells) in enumerate(panels):
            for j,cell in enumerate(cells):
                sheet.paste(cell,(j*256,i*202+22))
            for j,label in enumerate((f"Original {frame}","Classifier","Consensus","Refined","Temporal")):
                draw.text((j*256+4,i*202+4),label,fill="white")
        sheet.save(a.contact,quality=90)
    del m,ts
    mx.clear_cache()
if __name__=="__main__":main()
