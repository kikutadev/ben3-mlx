"""Development-only parity benchmark. Requires upstream checkout, torch and transformers."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import mlx.core as mx
import torch
from safetensors.torch import load_file
from ben3_mlx import BEN3
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research/upstream/src"))
from ben3.model import DPTSegmentation

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weights",default=str(ROOT/"weights/ben3.safetensors"))
    p.add_argument("--image",default=str(ROOT/"research/upstream/assets/BEN3-sheet-2.jpeg"))
    p.add_argument("--size",type=int,default=256)
    p.add_argument("--device",default="cpu")
    p.add_argument("--precision",choices=("fp16","fp32"),default="fp32")
    a=p.parse_args()
    torch.set_num_threads(4)
    im=Image.open(a.image).convert("RGB")
    # Use identical float32 preprocessing for both engines.
    m=BEN3(a.weights,image_size=a.size)
    x=m.preprocess([im])
    mx.eval(x)
    ref=DPTSegmentation().eval()
    raw=load_file(a.weights)
    target=ref.state_dict()
    mapping={}
    for k,v in raw.items():
        if k not in target and k.startswith("encoder.layer."):
            k=k.replace("encoder.layer.","encoder.model.layer.")
        mapping[k]=v
    ref.load_state_dict(mapping,strict=True)
    del raw,mapping,target
    ref=ref.to(a.device)
    tx=torch.from_numpy(np.array(x).transpose(0,3,1,2)).to(a.device)
    def sync():
        if a.device=="mps": torch.mps.synchronize()
    with torch.inference_mode():
        t=time.perf_counter()
        rm,rc=ref(tx)
        sync()
        ref_time=time.perf_counter()-t
        rm=rm.cpu().numpy().transpose(0,2,3,1)
        rc=rc.cpu().numpy()
    del ref,tx
    if a.device=="mps": torch.mps.empty_cache()
    if a.precision=="fp16":
        m=BEN3(a.weights,image_size=a.size,precision="fp16")
        x=x.astype(mx.float16)
        mx.eval(x)
    mx.reset_peak_memory()
    t=time.perf_counter()
    mm,mc=m.model(x)
    mx.eval(mm,mc)
    first=time.perf_counter()-t
    t=time.perf_counter()
    mm,mc=m.model(x)
    mx.eval(mm,mc)
    warm=time.perf_counter()-t
    mm,mc=np.array(mm,dtype=np.float32),np.array(mc,dtype=np.float32)
    assert np.isfinite(mm).all() and np.isfinite(mc).all(), "non-finite MLX outputs"
    sigmoid=lambda x: 1/(1+np.exp(-np.clip(x,-80,80)))
    ra=sigmoid(rm[...,rc.argmax(-1)[0]])
    ma=sigmoid(mm[...,mc.argmax(-1)[0]])
    union=np.logical_or(ra>.5,ma>.5).sum()
    print(json.dumps(dict(size=a.size,precision=a.precision,reference_device=a.device,reference_seconds=ref_time,mlx_first_seconds=first,mlx_warm_seconds=warm,mlx_peak_bytes=mx.get_peak_memory(),logit_mae=float(abs(rm-mm).mean()),classifier_max=float(abs(rc-mc).max()),reference_choice=int(rc.argmax()),mlx_choice=int(mc.argmax()),alpha_mae=float(abs(ra-ma).mean()),alpha_max=float(abs(ra-ma).max()),iou=float(np.logical_and(ra>.5,ma>.5).sum()/max(union,1)))))
if __name__=="__main__":main()
