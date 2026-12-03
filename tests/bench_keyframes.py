"""Compare approximate keyframe reuse to full inference on the same decoded frames."""
import argparse
import json
import time
import gc
from pathlib import Path
import cv2
import numpy as np
import mlx.core as mx
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.keyframe import KeyframeAlpha


def frames(path,limit):
    cap=cv2.VideoCapture(str(path))
    try:
        for _ in range(limit):
            ok,bgr=cap.read()
            if not ok:break
            yield cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("--frames",type=int,default=20)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    if a.frames<2:p.error("at least two frames required")
    m=BEN3(precision="fp16",low_memory=True)
    def infer(rgb):
        return m.predict_masks([Image.fromarray(rgb)])[0]
    first=next(frames(a.video,1))
    infer(first)
    del first
    mx.clear_cache()
    mx.reset_peak_memory()
    ref=[]
    t=time.perf_counter()
    for rgb in frames(a.video,a.frames):
        ref.append(infer(rgb))
    baseline=time.perf_counter()-t
    base_peak=mx.get_peak_memory()
    mx.clear_cache()
    mx.reset_peak_memory()
    state=KeyframeAlpha()
    t=time.perf_counter()
    out=[]
    for rgb in frames(a.video,a.frames):
        out.append(state.update(rgb,lambda:infer(rgb)))
    elapsed=time.perf_counter()-t
    peak=mx.get_peak_memory()
    assert len(out)==len(ref) and len(out)>=2
    rows=[]
    for x,y in zip(ref,out):
        x=x.astype(np.float32)/255
        y=y.astype(np.float32)/255
        d=np.abs(x-y)
        band=(x>.01)&(x<.99)
        union=((x>.5)|(y>.5)).sum()
        rows.append(dict(mae=float(d.mean()),edge_mae=float(d[band].mean()) if band.any() else None,
                         iou=float(((x>.5)&(y>.5)).sum()/union) if union else 1.0))
    report=dict(frames=len(ref),shape=list(ref[0].shape),base_seconds=baseline,reuse_seconds=elapsed,
                base_peak=base_peak,reuse_peak=peak,full_frames=state.full_frames,
                reused_frames=state.reused_frames,exact_frames=state.exact_frames,rows=rows)
    a.report.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}),flush=True)
    print("worst IoU",min(r["iou"] for r in rows),"max MAE",max(r["mae"] for r in rows),
          "max edge MAE",max((r["edge_mae"] or 0) for r in rows),flush=True)
    del m,state,ref,out
    gc.collect()
    mx.clear_cache()
if __name__=="__main__":main()
