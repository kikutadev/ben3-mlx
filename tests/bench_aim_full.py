"""Full original-resolution AIM-500 benchmark, resumable by image index.
Metrics match AIM core/evaluate.py whole-image definitions. No image bytes saved.
Development-only dependencies: scipy, pyarrow. OpenCV SAUF replaces regionprops.
"""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path
import cv2
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from ben3_mlx import BEN3, consensus_alpha
from ben3_mlx.model import resize
from ben3_mlx.refine import refine_alpha
from bench_alpha import metrics
from bench_aim_original import REVISION, SHA256


def gradient_magnitude(alpha):
    dy=gaussian_filter(alpha,1.4,order=(1,0),output=np.float32)
    dx=gaussian_filter(alpha,1.4,order=(0,1),output=np.float32)
    return np.sqrt(dx**2+dy**2)


def connectivity(pred,gt):
    # As in AIM: skip a threshold entirely if intersection is empty.
    levels=np.arange(0,1.1,.1)
    lm=np.full(pred.shape,-1,np.float32)
    for i in range(1,len(levels)):
        common=((pred>=levels[i])&(gt>=levels[i])).astype(np.uint8)
        if not common.any():
            continue
        n,labels,stats,_=cv2.connectedComponentsWithStatsWithAlgorithm(common,4,cv2.CV_32S,cv2.CCL_SAUF)
        if n<=1:
            continue
        # SAUF assigns row-major labels; argmax resolves ties as upstream.
        largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        lm[(lm==-1)&(labels!=largest)]=levels[i-1]
    lm[lm==-1]=1
    dp=pred-lm;dg=gt-lm
    pp=1-dp*(dp>=.15).astype(np.float32)
    pg=1-dg*(dg>=.15).astype(np.float32)
    return float(np.abs(pp-pg).sum(dtype=np.float64)/1000)


def evaluate(pred,gt,gt_grad,full):
    pred=np.rint(np.clip(pred,0,1)*255)/255
    out=metrics(pred,gt)
    out["sad"]=float(np.abs(pred-gt).sum(dtype=np.float64)/1000)
    if full:
        out["grad"]=float(np.square(gradient_magnitude(pred)-gt_grad).sum(dtype=np.float64)/10)
        out["conn"]=connectivity(pred,gt)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--limit",type=int,default=500,help="Maximum new rows in this invocation")
    a=p.parse_args()
    with a.parquet.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("unexpected parquet checksum")
    source=pq.ParquetFile(a.parquet)
    if source.metadata.num_rows!=500:
        raise ValueError("unexpected dataset size")
    if a.report.exists():
        report=json.loads(a.report.read_text())
        if report["revision"]!=REVISION or report["sha256"]!=SHA256 or report["protocol"]!="full-v1":
            raise ValueError("incompatible existing report")
    else:
        report=dict(revision=REVISION,sha256=SHA256,protocol="full-v1",precision="fp16",low_memory=True,grid=1024,rows=[])
    done={r["index"] for r in report["rows"]}
    cv2.setNumThreads(2)
    m=BEN3("weights/ben3.safetensors",precision="fp16",low_memory=True)
    count=0
    offset=0
    for group in range(source.num_row_groups):
        n=source.metadata.row_group(group).num_rows
        wanted=[i for i in range(offset,offset+n) if i not in done]
        if wanted:
            table=source.read_row_group(group)
            for i in wanted:
                row=table.slice(i-offset,1).to_pylist()[0]
                with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
                    im=ImageOps.exif_transpose(im).convert("RGB")
                    rgb=np.asarray(im);w,h=im.size;x=m.preprocess([im]);mx.eval(x)
                with Image.open(io.BytesIO(row["mask"]["bytes"])) as label:
                    assert label.size==(w,h) and label.format=="PNG",(i,label.size,label.format,(w,h))
                    gt=np.asarray(label.convert("L"),dtype=np.float32)/255
                t=time.perf_counter()
                masks,logits=m.forward_hypotheses(x)
                choice=mx.argmax(logits,axis=-1).reshape(-1,1,1,1)
                base=mx.take_along_axis(masks,choice,axis=-1)
                cons=consensus_alpha(masks,logits)
                mx.eval(base,cons,choice)
                forward_s=time.perf_counter()-t
                # Use the production selected-only path for every image.
                t=time.perf_counter()
                selected=m.forward(x);mx.eval(selected)
                selected_s=time.perf_counter()-t
                parity=float(mx.max(mx.abs(base.astype(mx.float32)-selected.astype(mx.float32))).item())
                base=selected
                del selected
                full_base=np.array(mx.clip(resize(base.astype(mx.float32),(h,w)),0,1))[0,:,:,0]
                full_cons=np.array(mx.clip(resize(cons.astype(mx.float32),(h,w)),0,1))[0,:,:,0]
                del masks,logits,base,cons,x
                grad=gradient_magnitude(gt)
                result=dict(index=i,name=row["image_name"],category=row["category"],type=row["type"],width=w,height=h,
                            choice=int(choice.item()),forward_s=forward_s,selected_s=selected_s,selected_parity_max=parity)
                result["base"]=evaluate(full_base,gt,grad,True)
                result["base_refined"]=evaluate(refine_alpha(rgb,full_base),gt,grad,False)
                result["consensus"]=evaluate(full_cons,gt,grad,False)
                result["consensus_refined"]=evaluate(refine_alpha(rgb,full_cons),gt,grad,True)
                report["rows"].append(result)
                report["rows"].sort(key=lambda r:r["index"])
                tmp=a.report.with_suffix(".partial")
                tmp.write_text(json.dumps(report,indent=2)+"\n")
                tmp.replace(a.report)
                count+=1
                if count%10==0 or count==a.limit:
                    print(f"{len(report['rows'])}/500",flush=True)
                if count>=a.limit:
                    return
        offset+=n
    print(f"{len(report['rows'])}/500",flush=True)

if __name__=="__main__":
    main()
