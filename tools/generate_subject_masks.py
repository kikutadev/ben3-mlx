"""Optional SAM3-MLX adapter. Run separately from BEN3 to release model memory.

Requires a separately installed/licensed sam3-mlx and compatible checkpoint.
No SAM3 code or weights are included in BEN3-MLX.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("output",type=Path,help="new directory for frame-indexed PNGs")
    p.add_argument("--prompt",required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--resolution",type=int,default=1008)
    p.add_argument("--threshold",type=float,default=.5)
    p.add_argument("--allow-empty",action="store_true",help="emit transparent mask for missed detections")
    a=p.parse_args()
    if not 0<=a.threshold<=1:p.error("threshold must be between zero and one")
    if a.resolution<14 or a.resolution%14:p.error("resolution must be a multiple of 14")
    if not a.checkpoint.is_file():p.error("checkpoint not found")
    if a.output.exists():p.error("output directory must not exist")
    from sam3_mlx import build_sam3_image_model
    from sam3_mlx.model.sam3_image_processor import Sam3Processor
    import mlx.core as mx
    model=build_sam3_image_model(checkpoint_path=a.checkpoint,load_from_HF=False,precision="bf16")
    processor=Sam3Processor(model,resolution=a.resolution)
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened():raise OSError(f"Cannot open {a.video}")
    a.output.mkdir(parents=True)
    rows=[]
    try:
        while True:
            ok,bgr=cap.read()
            if not ok:break
            index=len(rows)
            im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            t=time.perf_counter()
            mx.reset_peak_memory()
            state=processor.set_image(im)
            state=processor.set_text_prompt(a.prompt,state)
            scores=np.asarray(state["scores"])
            masks=np.asarray(state["masks"])
            best=int(scores.argmax()) if len(scores) else None
            score=float(scores[best]) if best is not None else None
            if score is None or score<a.threshold:
                if not a.allow_empty:
                    raise RuntimeError(f"No confident subject detection at frame {index}")
                mask=np.zeros(bgr.shape[:2],bool)
            else:
                mask=np.squeeze(masks[best]).astype(bool)
            if mask.shape!=bgr.shape[:2]:raise ValueError("Guide shape mismatch")
            Image.fromarray(mask.astype(np.uint8)*255).save(a.output/f"{index:06d}.png")
            rows.append(dict(frame=index,score=score,detections=len(scores),
                             area=float(mask.mean()),seconds=time.perf_counter()-t,
                             peak=mx.get_peak_memory()))
            del state,masks,scores,mask
            if (index+1)%12==0:
                print(index+1,"frames",flush=True)
                mx.clear_cache()
        if not rows:raise ValueError("No frames decoded")
        # A manifest is written only on complete success.
        with a.video.open("rb") as f:
            sha=hashlib.sha256()
            for chunk in iter(lambda:f.read(1024*1024),b""):
                sha.update(chunk)
            digest=sha.hexdigest()
        (a.output/"manifest.json").write_text(json.dumps(dict(source_sha256=digest,prompt=a.prompt,
            resolution=a.resolution,threshold=a.threshold,allow_empty=a.allow_empty,frames=len(rows),
            rows=rows),indent=2)+"\n")
        print(f"{len(rows)} frames -> {a.output}",flush=True)
    finally:
        cap.release()
        del model,processor
        mx.clear_cache()

if __name__=="__main__":main()
