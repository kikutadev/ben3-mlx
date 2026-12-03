"""Original-resolution AIM-500 evaluation, using original parquet image bytes.
Install pyarrow for this evaluation only. Not required at runtime.
"""
import argparse
import io
import json
import hashlib
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
import mlx.core as mx
from PIL import Image, ImageOps
from ben3_mlx import BEN3, consensus_alpha
from ben3_mlx.model import resize
from ben3_mlx.refine import refine_alpha
from bench_alpha import metrics
from experiment_rgb_guided import refine_rgb

REVISION="d448a90ad3769eae2264086724cf7c8d03404a3b"
SHA256="26ebf8c39e7c4e2e7fcf7daaf1e415eeb76a49bb809cb8f7d81cf102f0aeb1ef"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--rgb-guide",action="store_true")
    p.add_argument("--part",type=int,choices=[0,1],required=True)
    p.add_argument("--per-category",type=int,default=3)
    a=p.parse_args()
    with a.parquet.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==SHA256
    source=pq.ParquetFile(a.parquet)
    metadata=source.read(columns=["image_name","category","type"]).to_pylist()
    groups=defaultdict(list)
    for i,row in enumerate(metadata):groups[row["category"]].append(i)
    selected=set()
    for category,indices in groups.items():
        # Interleaved fixed development and holdout; oversample transparent.
        count=min(len(indices)//2, 8 if category=="transparent" else a.per_category)
        offsets=np.linspace(0,len(indices)-1,2*count,dtype=int)
        selected.update(indices[j] for j in offsets[a.part::2])
    m=BEN3("weights/ben3.safetensors",precision="fp16",low_memory=True)
    rows=[]
    offset=0
    for group in range(source.num_row_groups):
        n=source.metadata.row_group(group).num_rows
        wanted=[i for i in range(offset,offset+n) if i in selected]
        if wanted:
            table=source.read_row_group(group)
            for i in wanted:
                row=table.slice(i-offset,1).to_pylist()[0]
                with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
                    im=ImageOps.exif_transpose(im).convert("RGB")
                    rgb=np.asarray(im);w,h=im.size;x=m.preprocess([im]);mx.eval(x)
                with Image.open(io.BytesIO(row["mask"]["bytes"])) as label:
                    assert label.size==(w,h),(i,label.size,(w,h))
                    assert label.format=="PNG",(i,label.format)
                    gt=np.asarray(label.convert("L"),dtype=np.float32)/255
                t=time.perf_counter()
                z=m.forward(x);mx.eval(z);base_s=time.perf_counter()-t
                t=time.perf_counter()
                masks,logits=m.forward_hypotheses(x)
                consensus=consensus_alpha(masks,logits);mx.eval(consensus)
                consensus_s=time.perf_counter()-t
                del masks,logits
                result=dict(index=i,name=row["image_name"],category=row["category"],type=row["type"],width=w,height=h,base_s=base_s,consensus_s=consensus_s)
                for key,alpha in (("base",z),("consensus",consensus)):
                    full=np.array(mx.clip(resize(alpha.astype(mx.float32),(h,w)),0,1))[0,:,:,0]
                    refined=refine_alpha(rgb,full)
                    variants=[(key,full),(key+"_refined",refined)]
                    if a.rgb_guide:
                        t=time.perf_counter()
                        rgb_refined=refine_rgb(rgb,full)
                        result[key+"_rgb_seconds"]=time.perf_counter()-t
                        variants.append((key+"_rgb",rgb_refined))
                    for mode,arr in variants:
                        arr=np.rint(arr*255)/255
                        met=metrics(arr,gt)
                        met["sad"]=float(np.abs(arr-gt).sum(dtype=np.float64)/1000)
                        result[mode]=met
                rows.append(result)
                print(i,row["category"],round(result["base"]["mae"],4),round(result["consensus_refined"]["mae"],4),flush=True)
                a.report.write_text(json.dumps(dict(revision=REVISION,sha256=SHA256,part=a.part,selection=sorted(selected),rows=rows),indent=2)+"\n")
        offset+=n
    assert len(rows)==len(selected)
if __name__=="__main__":main()
