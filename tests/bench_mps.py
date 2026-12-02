"""GPU-only benchmark using identical inputs and checkpoint; run each engine in a separate process.
Run from repository root. Requires development-only torch, transformers and upstream checkout.
Manifest: JSON list of {"name": "...", "image": "path", "label": optional "path"}.
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import cv2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--engine",choices=["mps","mlx"],required=True)
    p.add_argument("--precision",choices=["fp32","fp16"],required=True)
    p.add_argument("--mode",choices=["all","selected"],default="all")
    p.add_argument("--repeat",type=int,default=5)
    p.add_argument("--skip-unused-encoder",action="store_true",help="MPS only: skip final unused encoder block and norm, as MLX does")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--weights",default="weights/ben3.safetensors")
    p.add_argument("--size",type=int,default=1024)
    args=p.parse_args()
    if args.repeat<1:p.error("repeat must be positive")
    manifest=json.loads(args.manifest.read_text())
    rows=[]; arrays={}
    if args.engine=="mps":
        # Never silently fall back to CPU for an unsupported MPS operator.
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
        import torch
        import torch.nn.functional as F
        from safetensors.torch import load_file
        sys.path.insert(0,str(Path("research/upstream/src").resolve()))
        from ben3.model import DPTSegmentation
        assert torch.backends.mps.is_available()
        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        dtype=torch.float16 if args.precision=="fp16" else torch.float32
        model=DPTSegmentation().eval()
        raw=load_file(args.weights)
        target=model.state_dict()
        model.load_state_dict({(k.replace("encoder.layer.","encoder.model.layer.") if k not in target and k.startswith("encoder.layer.") else k):v for k,v in raw.items()},strict=True)
        del raw,target
        model=model.to(device="mps",dtype=dtype)
        if args.skip_unused_encoder:
            model.encoder.model.layer=model.encoder.model.layer[:11]
            model.encoder.norm=torch.nn.Identity()
        if args.mode=="selected":
            # Same chosen-head algorithm as MLX. Preserve upstream interpolation and encoder.
            import types
            head=model.seg_head
            saved={}
            head.classifier_head.register_forward_hook(lambda mod,ins,out:saved.update(cls=out))
            def chosen(self,x,target_size):
                feat=self.upsample_2x(self.output_conv1(x))
                feat=F.interpolate(feat,size=target_size,mode="bilinear",align_corners=False,antialias=False)
                index=int(saved["cls"].argmax(-1).item())
                return self.mask_heads[index](feat)
            head.mask_head.forward=types.MethodType(chosen,head.mask_head)
        def prepare(x):
            return torch.from_numpy(x.transpose(0,3,1,2).copy()).to(device="mps",dtype=dtype)
        @torch.inference_mode()
        def forward(x):
            masks,cls=model(x)
            if args.mode=="all":
                idx=cls.argmax(-1)[:,None,None,None].expand(-1,1,masks.shape[-2],masks.shape[-1])
                masks=masks.gather(1,idx)
            return masks.sigmoid(),cls
        def sync():torch.mps.synchronize()
        def to_np(y):return y.float().cpu().numpy()[0,0]
        def choice(y):return int(y.argmax(-1).item())
        def mem():return torch.mps.current_allocated_memory(),torch.mps.driver_allocated_memory()
        version=torch.__version__
    else:
        import mlx.core as mx
        from ben3_mlx import BEN3
        assert mx.metal.is_available()
        mx.set_default_device(mx.gpu)
        model=BEN3(args.weights,args.size,args.precision)
        dtype=mx.float16 if args.precision=="fp16" else mx.float32
        def prepare(x):
            t=mx.array(x).astype(dtype);mx.eval(t);return t
        def forward(x):
            if args.mode=="selected":
                # Public optimized API returns selected alpha; class index obtained separately outside timings only if needed.
                y=model.forward(x);mx.eval(y);return y,None
            masks,cls=model.model(x)
            idx=mx.argmax(cls,axis=-1)
            y=mx.sigmoid(mx.take_along_axis(masks,idx[:,None,None,None],axis=-1))
            mx.eval(y,cls)
            return y,cls
        def sync():mx.synchronize()
        def to_np(y):return np.array(y,dtype=np.float32)[0,:,:,0]
        def choice(y):return int(mx.argmax(y,axis=-1).item()) if y is not None else None
        def mem():return mx.get_active_memory(),mx.get_peak_memory()
        version=mx.__version__
    for i,item in enumerate(manifest):
        with Image.open(item["image"]) as im:
            im=ImageOps.exif_transpose(im).convert("RGB")
            rgb=cv2.resize(np.asarray(im),(args.size,args.size),interpolation=cv2.INTER_LANCZOS4)
        normalized=(rgb.astype(np.float32)/np.float32(255)-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        x=prepare(normalized[None]);sync()
        for _ in range(2):
            y,cls=forward(x);sync();del y,cls
        if args.engine=="mlx":mx.reset_peak_memory()
        times=[];memory=[]
        for _ in range(args.repeat):
            sync();t=time.perf_counter()
            y,cls=forward(x);sync()
            times.append(time.perf_counter()-t)
            memory.append(mem())
            if _!=args.repeat-1:del y,cls
        arr=to_np(y)
        if args.engine=="mps":assert bool(torch.isfinite(cls).all().item()),"non-finite classifier"
        assert np.isfinite(arr).all(),"non-finite alpha"
        arrays[str(i)]=arr
        row=dict(name=item["name"],median_s=statistics.median(times),min_s=min(times),max_s=max(times),times_s=times,allocated_bytes=max(m[0] for m in memory),memory_metric_bytes=max(m[1] for m in memory),choice=choice(cls),alpha_mean=float(arr.mean()))
        if item.get("label"):
            with Image.open(item["label"]) as im:gt=np.asarray(im.convert("L").resize((args.size,args.size),Image.Resampling.NEAREST))>127
            pr=arr>.5
            row["gt_iou"]=float(np.logical_and(pr,gt).sum()/max(1,np.logical_or(pr,gt).sum()))
        print(json.dumps(row),flush=True);rows.append(row)
        del y,cls,x
    args.output.write_text(json.dumps(dict(engine=args.engine,precision=args.precision,mode=args.mode,skip_unused_encoder=args.skip_unused_encoder,version=version,size=args.size,repeat=args.repeat,rows=rows),indent=2))
    np.savez_compressed(args.output.with_suffix(".npz"),**arrays)
if __name__=="__main__":main()
