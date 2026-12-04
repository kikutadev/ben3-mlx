"""Sustained video inference: full frame hashes and memory, no retained images."""
import argparse, hashlib, json, resource, statistics, time
from pathlib import Path
import cv2
import mlx.core as mx
import numpy as np
from PIL import Image
from ben3_mlx import BEN3

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--frames",type=int,default=240)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--low-memory",action="store_true")
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",precision="fp16",low_memory=a.low_memory)
    def frames(n):
        cap=cv2.VideoCapture(a.source)
        try:
            for _ in range(n):
                ok,bgr=cap.read()
                if not ok:break
                yield Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        finally:cap.release()
    for _ in m.iter_masks(frames(a.batch_size),a.batch_size):pass
    mx.clear_cache();mx.reset_peak_memory()
    start=time.perf_counter();last=start;rows=[]
    def save():
        elapsed=time.perf_counter()-start
        r=dict(source=a.source,requested=a.frames,batch=a.batch_size,low=a.low_memory,
               frames=len(rows),elapsed_s=elapsed,fps=len(rows)/elapsed,
               peak_bytes=mx.get_peak_memory(),rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=rows)
        tmp=a.report.with_suffix(".partial");tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.report)
    for i,(_,alpha) in enumerate(m.iter_masks(frames(a.frames),a.batch_size)):
        now=time.perf_counter()
        rows.append(dict(index=i,seconds=now-last,active_bytes=mx.get_active_memory(),
                         cache_bytes=mx.get_cache_memory(),sha256=hashlib.sha256(alpha).hexdigest(),
                         foreground_pixels=int(np.count_nonzero(alpha>127)),alpha_sum=int(alpha.sum())))
        last=now
        if (i+1)%24==0:
            save()
            print(i+1,round((i+1)/(now-start),3),mx.get_peak_memory(),flush=True)
    save()
    assert len(rows)==a.frames,(len(rows),a.frames)
if __name__=="__main__":main()
