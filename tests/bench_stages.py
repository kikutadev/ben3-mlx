"""BEN3 stage timings and paired GPU experiments on retained real inputs."""
import argparse
import io
import json
import statistics
import subprocess
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.model import Decoder, Residual, Block, rotate, rope

SDPA = mx.fast.scaled_dot_product_attention
DECODE = Decoder.decode
GELU = nn.gelu
BLOCK = Block.__call__

def aligned(q,k,v,*,scale,**kwargs):
    n = q.shape[-2]
    pad = (-n) % 32
    if not pad or kwargs:
        return SDPA(q,k,v,scale=scale,**kwargs)
    widths = [(0,0),(0,0),(0,pad),(0,0)]
    mask = (mx.arange(n+pad) < n)[None,None,None,:]
    return SDPA(mx.pad(q,widths),mx.pad(k,widths),mx.pad(v,widths),
                scale=scale,mask=mask)[:,:,:n,:]

def staged(self,features,eager=False):
    s=self.scratch
    def project(i):
        return getattr(s,f"layer{i+1}_rn")(self.resize_layers[i](self.projects[i](features[i])))
    x=project(3)
    for i in (2,1,0):
        skip=project(i)
        x=getattr(s,f"refinenet{i+2}")(x,skip=None if i==2 else prev,size=skip.shape[1:3])
        if eager: mx.eval(x,skip)
        prev=skip
    x=s.refinenet1(x,prev)
    if self.chunked_pool and x.dtype==mx.float16 and x.shape[1]>32:
        sums=[mx.sum(x[:,i:i+32].astype(mx.float32),axis=(1,2)) for i in range(0,x.shape[1],32)]
        cls=(mx.sum(mx.stack(sums),axis=0)/(x.shape[1]*x.shape[2])).astype(x.dtype)
    else:
        cls=mx.mean(x.astype(mx.float32),axis=(1,2)).astype(x.dtype)
    for layer in self.classifier_head[2:]: cls=layer(cls)
    return x,cls

def staged_eager(self,features):
    return staged(self,features,True)

def load(path,seconds):
    if Path(path).suffix.lower() in (".png",".jpg",".jpeg",".webp"):
        return Image.open(path)
    return Image.open(io.BytesIO(subprocess.check_output(["ffmpeg","-v","error","-ss",str(seconds),
        "-i",path,"-frames:v","1","-f","image2pipe","-vcodec","png","-"])))

def profile(m,x):
    result={}
    def measure(name,fn):
        start=time.perf_counter()
        a=fn();mx.eval(a)
        result[name]=time.perf_counter()-start
        return a
    e=m.model.encoder;d=m.model.seg_head
    y=measure("embedding",lambda:e.embeddings(x))
    h,w=x.shape[1]//16,x.shape[2]//16
    c,s=rope(h,w,y.dtype);mx.eval(c,s)
    fs=[]
    for i,b in enumerate(e.layer,1):
        y=measure(f"attention{i}",lambda:y+b.layer_scale1(b.attention(b.norm1(y),c,s)))
        y=measure(f"mlp{i}",lambda:y+b.layer_scale2(b.mlp(b.norm2(y))))
        if i in (2,5,8,11):fs.append(y[:,5:].reshape(x.shape[0],h,w,768))
    z,cls=measure("decoder",lambda:d.decode(fs))
    measure("head",lambda:d.mask_head.selected(z,x.shape[1:3],mx.argmax(cls,axis=-1)))
    return {k:sum(v for n,v in result.items() if n.startswith(k)) for k in ("embedding","attention","mlp","decoder","head")}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("inputs",nargs="+")
    p.add_argument("--precision",default="fp16",choices=["fp16","fp32"])
    p.add_argument("--repeat",type=int,default=4)
    p.add_argument("--seconds",type=float,default=3)
    p.add_argument("--low-memory",action="store_true")
    p.add_argument("--aspect",action="store_true")
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--variants",nargs="+",default=["aligned","staged","staged_eager"],choices=["aligned","staged","staged_eager","chunked_pool","stripe32","stripe96","stripe128","head128","head192","head384","gelu_tanh","gelu_sigmoid","fused_mlp_residual","fused_attention_residual","fused_both_residual"])
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",precision=a.precision,low_memory=a.low_memory,aspect=a.aspect)
    rows=[]
    base_pool=m.model.seg_head.chunked_pool
    residuals=[module for _,module in m.model.named_modules() if isinstance(module,Residual)]
    base_stripes=[module.stripe_rows for module in residuals]
    head=m.model.seg_head.mask_head
    base_head=head.stripe_rows
    fused={}
    def prepare_fused():
        if fused:
            return
        for block in m.model.encoder.layer[:11]:
            for key,proj,scale in (("attn",block.attention.o_proj,block.layer_scale1.lambda1),
                                   ("mlp",block.mlp.down_proj,block.layer_scale2.lambda1)):
                weight=(proj.weight.astype(mx.float32)*scale.astype(mx.float32)[:,None]).astype(proj.weight.dtype)
                bias=(proj.bias.astype(mx.float32)*scale.astype(mx.float32)).astype(proj.bias.dtype)
                mx.eval(weight,bias)
                fused[(id(block),key)]=(weight,bias)
    def fused_block(mode):
        def call(block,x,c,s):
            if mode in ("fused_attention_residual","fused_both_residual"):
                a=block.attention
                inp=block.norm1(x)
                b,n,d=inp.shape
                def heads(v):return v.reshape(b,n,12,64).transpose(0,2,1,3)
                q,k,v=heads(a.q_proj(inp)),heads(a.k_proj(inp)),heads(a.v_proj(inp))
                z=SDPA(rotate(q,c,s),rotate(k,c,s),v,scale=.125).transpose(0,2,1,3).reshape(b,n,d)
                w,bias=fused[(id(block),"attn")]
                x=mx.addmm(x+bias,z,w.T)
            else:
                x=x+block.layer_scale1(block.attention(block.norm1(x),c,s))
            if mode in ("fused_mlp_residual","fused_both_residual"):
                z=nn.gelu(block.mlp.up_proj(block.norm2(x)))
                w,bias=fused[(id(block),"mlp")]
                return mx.addmm(x+bias,z,w.T)
            return x+block.layer_scale2(block.mlp(block.norm2(x)))
        return call
    def configure(name):
        if name.startswith("fused_"):
            prepare_fused()
            Block.__call__=fused_block(name)
        else:
            Block.__call__=BLOCK
        nn.gelu={"gelu_tanh":nn.gelu_approx,"gelu_sigmoid":nn.gelu_fast_approx}.get(name,GELU)
        for module,rows in zip(residuals,base_stripes):
            module.stripe_rows=int(name[6:]) if name.startswith("stripe") else rows
        head.stripe_rows=int(name[4:]) if name.startswith("head") else base_head
        m.model.seg_head.chunked_pool=base_pool or name=="chunked_pool"
        mx.fast.scaled_dot_product_attention=aligned if name=="aligned" else SDPA
        Decoder.decode={"staged":staged,"staged_eager":staged_eager}.get(name,DECODE)
    try:
        for path in a.inputs:
            with load(path,a.seconds) as im:x=m.preprocess([im]*a.batch)
            mx.eval(x)
            def run(name):
                configure(name);mx.reset_peak_memory();mx.synchronize()
                t=time.perf_counter();y=m.forward(x);mx.eval(y);mx.synchronize()
                return y,time.perf_counter()-t,mx.get_peak_memory()
            ref,first,_=run("base")
            ref=np.array(ref,dtype=np.float32)
            run("base")
            prof=[profile(m,x) for _ in range(3)]
            variants={}
            for name in a.variants:
                y,_,_=run(name)
                arr=np.array(y,dtype=np.float32);del y
                delta=np.abs(arr-ref);edge=(ref>.05)&(ref<.95)
                metrics=dict(mae=float(delta.mean()),max_error=float(delta.max()),
                    iou=float(np.logical_and(arr>.5,ref>.5).sum()/max(1,np.logical_or(arr>.5,ref>.5).sum())),
                    partial_mae=float(delta[edge].mean()) if edge.any() else None)
                times={"base":[],"candidate":[]};peaks={"base":[],"candidate":[]}
                for i in range(a.repeat):
                    pair=[("base","base"),("candidate",name)]
                    if i%2:pair.reverse()
                    for key,mode in pair:
                        y,t,peak=run(mode);del y
                        times[key].append(t);peaks[key].append(peak)
                variants[name]=dict(**metrics,times_s=times,peak_bytes=peaks,median_s={k:statistics.median(v) for k,v in times.items()})
            configure("base")
            rows.append(dict(input=path,first_s=first,profile_s=prof,variants=variants))
    finally:configure("base")
    print(json.dumps(dict(fused_weight_memory_note="If fusion is tested, cached folded weights remain resident after preparation in both paths; absolute peak is not a production memory claim.",precision=a.precision,seconds=a.seconds,low_memory=a.low_memory,aspect=a.aspect,batch=a.batch,rows=rows),indent=2))
if __name__=="__main__":main()
