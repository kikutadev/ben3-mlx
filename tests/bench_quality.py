"""Compare soft masks at a common grid, optionally against dataset labels.

Manifest JSON: list of {"image": path, "label": optional path, "name": optional name}.
All paths are relative to the current directory. Dataset images are not bundled.
"""
import argparse,json,time,statistics
from pathlib import Path
import mlx.core as mx
import numpy as np
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.model import resize

def iou(a,b):
    a,b=a>.5,b>.5
    union=np.logical_or(a,b).sum()
    return float(np.logical_and(a,b).sum()/union) if union else 1.0

def metrics(a,b):
    delta=np.abs(a-b)
    band=(b>.01)&(b<.99)
    return dict(mae=float(delta.mean()),max_error=float(delta.max()),
        edge_mae=float(delta[band].mean()) if band.any() else None,iou=iou(a,b))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--precision",choices=["fp32","fp16"],default="fp16")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--flip-ensemble",action="store_true")
    p.add_argument("--low-memory",action="store_true")
    p.add_argument("--encoder-bits",type=int,choices=[4,8],help="experimental encoder linear-only quantization")
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--reference",type=Path)
    p.add_argument("--save-reference",type=Path)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    if a.repeat<1:p.error("repeat must be positive")
    manifest=json.loads(a.manifest.read_text())
    model=BEN3(a.weights,a.size,a.precision,low_memory=a.low_memory,flip_ensemble=a.flip_ensemble)
    if a.encoder_bits:
        import mlx.nn as nn
        nn.quantize(model.model.encoder,group_size=64,bits=a.encoder_bits,class_predicate=lambda path,mod:isinstance(mod,nn.Linear))
        mx.eval(model.model.parameters())
    rows=[]
    if a.save_reference:a.save_reference.mkdir(parents=True,exist_ok=True)
    for i,item in enumerate(manifest):
        with Image.open(item["image"]) as im: x=model.preprocess([im])
        mx.eval(x)
        def run():
            t=time.perf_counter()
            y=model.forward(x);mx.eval(y)
            return y,time.perf_counter()-t
        run()
        mx.clear_cache();mx.reset_peak_memory()
        times=[]
        for _ in range(a.repeat):
            y,t=run();times.append(t)
        peak=mx.get_peak_memory()
        arr=np.array(resize(y.astype(mx.float32),(1024,1024)))[0,:,:,0]
        assert np.isfinite(arr).all()
        row=dict(name=item.get("name",item["image"]),median_s=statistics.median(times),peak_bytes=peak)
        if a.reference:
            row["reference"]=metrics(arr,np.load(a.reference/f"{i}.npy"))
        if a.save_reference:np.save(a.save_reference/f"{i}.npy",arr)
        if item.get("label"):
            with Image.open(item["label"]) as mask:
                gt=np.asarray(mask.convert("L").resize((1024,1024),Image.Resampling.NEAREST),dtype=np.float32)/255
            # DIS labels are binary; dataset viewer may re-encode PNG as JPEG.
            gt=(gt>.5).astype(np.float32)
            row["ground_truth"]=metrics(arr,gt)
        rows.append(row)
        print(json.dumps(row),flush=True)
    report=dict(precision=a.precision,size=a.size,low_memory=a.low_memory,flip_ensemble=a.flip_ensemble,encoder_bits=a.encoder_bits,repeat=a.repeat,rows=rows)
    if a.report:a.report.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__": main()
