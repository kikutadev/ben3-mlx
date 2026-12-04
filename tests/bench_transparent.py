"""Diagnose resolution and native-head limits on transparent AIM-500 labels.
Oracle results use ground truth and cannot be deployed. No tuning on test labels.
"""
import argparse, hashlib, io, json, time
from pathlib import Path
import cv2
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from ben3_mlx import BEN3, consensus_alpha
from ben3_mlx.model import resize
from ben3_mlx.refine import refine_alpha
from bench_alpha import metrics
from bench_aim_original import REVISION, SHA256

SIZES=(768,1024,1536)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--limit",type=int,default=34)
    a=p.parse_args()
    with a.parquet.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("unexpected dataset checksum")
    source=pq.ParquetFile(a.parquet)
    metadata=source.read(columns=["category"]).to_pylist()
    selected={i for i,r in enumerate(metadata) if r["category"]=="transparent"}
    assert len(selected)==34
    report=json.loads(a.report.read_text()) if a.report.exists() else dict(revision=REVISION,sha256=SHA256,sizes=SIZES,rows=[])
    if report["sha256"]!=SHA256 or tuple(report["sizes"])!=SIZES:
        raise ValueError("incompatible report")
    done={r["index"] for r in report["rows"]}
    model=BEN3("weights/ben3.safetensors",precision="fp16",low_memory=True)
    offset=0;count=0
    for group in range(source.num_row_groups):
        n=source.metadata.row_group(group).num_rows
        wanted=sorted(selected.intersection(range(offset,offset+n))-done)
        if wanted:
            table=source.read_row_group(group)
            for i in wanted:
                row=table.slice(i-offset,1).to_pylist()[0]
                with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
                    im=ImageOps.exif_transpose(im).convert("RGB");rgb=np.asarray(im);w,h=im.size
                with Image.open(io.BytesIO(row["mask"]["bytes"])) as label:
                    assert label.format=="PNG" and label.size==(w,h)
                    gt=np.asarray(label.convert("L"),dtype=np.float32)/255
                # Diagnostic: soft alpha at least 8 source pixels from background.
                # Excludes the outer contour, but is not a semantic material annotation.
                interior=(gt>.05)&(gt<.95)&(cv2.distanceTransform((gt>.05).astype(np.uint8),cv2.DIST_L2,5)>8)
                def score(pred):
                    a=np.rint(np.clip(pred,0,1)*255)/255
                    m=metrics(a,gt)
                    m["interior_mae"]=float(np.abs(a[interior]-gt[interior]).mean()) if interior.any() else None
                    return m
                result=dict(index=i,name=row["image_name"],type=row["type"],width=w,height=h,interior_pixels=int(interior.sum()),grids={})
                for size in SIZES:
                    model.image_size=size
                    x=model.preprocess([im]);mx.eval(x)
                    mx.reset_peak_memory();mx.synchronize();t=time.perf_counter()
                    masks,logits=model.forward_hypotheses(x);cons=consensus_alpha(masks,logits)
                    mx.eval(masks,logits,cons);mx.synchronize()
                    elapsed=time.perf_counter()-t;peak=mx.get_peak_memory()
                    choice=int(mx.argmax(logits,axis=-1).item())
                    def full(z):
                        return np.array(mx.clip(resize(z.astype(mx.float32),(h,w)),0,1))[0,:,:,0]
                    heads=[full(masks[:,:,:,k:k+1]) for k in range(3)]
                    scores=[score(z) for z in heads]
                    best=min(range(3),key=lambda k:scores[k]["mae"])
                    c=full(cons)
                    result["grids"][str(size)]=dict(selected=scores[choice],oracle=scores[best],heads=scores,choice=choice,oracle_choice=best,
                        consensus=score(c),refined=score(refine_alpha(rgb,c)),seconds=elapsed,peak_bytes=peak)
                    del x,masks,logits,cons,heads,c
                report["rows"].append(result)
                report["rows"].sort(key=lambda r:r["index"])
                tmp=a.report.with_suffix(".partial")
                tmp.write_text(json.dumps(report,indent=2)+"\n");tmp.replace(a.report)
                count+=1
                print(f"{len(report['rows'])}/34 index={i}",flush=True)
                if count>=a.limit:return
        offset+=n
if __name__=="__main__":main()
