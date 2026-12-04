"""Real encoder attention dispatch benchmark; no random QKV proxy."""
import argparse,json,time,statistics
import mlx.core as mx
import numpy as np
from ben3_mlx import BEN3
from ben3_mlx.model import Attention,rope,rotate
from bench_stages import load
SDPA=mx.fast.scaled_dot_product_attention

def dispatch(q,k,v,mode,scale=.125):
    if mode=="base":return SDPA(q,k,v,scale=scale)
    if mode=="contiguous":return SDPA(mx.contiguous(q),mx.contiguous(k),mx.contiguous(v),scale=scale)
    if mode=="value_contiguous":return SDPA(q,k,mx.contiguous(v),scale=scale)
    b,h,n,d=q.shape
    if mode=="head_batch":
        return SDPA(q.reshape(b*h,1,n,d),k.reshape(b*h,1,n,d),v.reshape(b*h,1,n,d),scale=scale).reshape(b,h,n,d)
    if mode=="prefix_split":
        return mx.concatenate([SDPA(q[:,:,:5],k,v,scale=scale),SDPA(q[:,:,5:],k,v,scale=scale)],axis=2)
    group=int(mode.split("_")[1])
    return mx.concatenate([SDPA(q[:,i:i+group],k[:,i:i+group],v[:,i:i+group],scale=scale)
                           for i in range(0,h,group)],axis=1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--precision",default="fp16",choices=["fp16","fp32"])
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--aspect",action="store_true")
    p.add_argument("--repeat",type=int,default=5)
    p.add_argument("--modes",nargs="+",default=["contiguous","value_contiguous","head_batch","group_1","group_2","group_3","group_4","group_6","prefix_split"])
    p.add_argument("--full",action="store_true")
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",precision=a.precision,image_size=a.size,aspect=a.aspect)
    with load(a.input,3) as im:x=m.preprocess([im])
    mx.eval(x)
    e=m.model.encoder
    y=e.embeddings(x);c,s=rope(x.shape[1]//16,x.shape[2]//16,y.dtype);mx.eval(y,c,s)
    rows=[]
    def bench(base,alt):
        def run(fn):
            mx.reset_peak_memory();mx.synchronize();t=time.perf_counter()
            z=fn();mx.eval(z);mx.synchronize()
            return z,time.perf_counter()-t,mx.get_peak_memory()
        ref,_,_=run(base);test,_,_=run(alt)
        ref,test=np.array(ref,dtype=np.float32),np.array(test,dtype=np.float32)
        metrics=dict(mae=float(np.abs(ref-test).mean()),max_error=float(np.abs(ref-test).max()))
        if a.full:
            metrics["iou"]=float(np.logical_and(ref>.5,test>.5).sum()/max(1,np.logical_or(ref>.5,test>.5).sum()))
        times={"base":[],"candidate":[]};peaks={"base":[],"candidate":[]}
        for i in range(a.repeat):
            pairs=[("base",base),("candidate",alt)]
            if i%2:pairs.reverse()
            for key,fn in pairs:
                z,t,peak=run(fn);del z
                times[key].append(t);peaks[key].append(peak)
        return dict(**metrics,times_s=times,peak_bytes=peaks,median_s={k:statistics.median(v) for k,v in times.items()})
    if a.full:
        original=Attention.__call__
        def variant(mode):
            def call(self,x,c,s):
                b,n,d=x.shape
                def heads(v):return v.reshape(b,n,12,64).transpose(0,2,1,3)
                q,k,v=heads(self.q_proj(x)),heads(self.k_proj(x)),heads(self.v_proj(x))
                z=dispatch(rotate(q,c,s),rotate(k,c,s),v,mode)
                return self.o_proj(z.transpose(0,2,1,3).reshape(b,n,d))
            return call
        def forward(fn):
            Attention.__call__=fn
            return m.forward(x)
        try:
            for mode in a.modes:
                rows.append(dict(mode=mode,**bench(lambda:forward(original),lambda:forward(variant(mode)))))
        finally:Attention.__call__=original
    else:
        for i,block in enumerate(e.layer[:11]):
            if i in (0,5,10):
                inp=block.norm1(y);att=block.attention
                b,n,d=inp.shape
                def heads(v):return v.reshape(b,n,12,64).transpose(0,2,1,3)
                q,k,v=rotate(heads(att.q_proj(inp)),c,s),rotate(heads(att.k_proj(inp)),c,s),heads(att.v_proj(inp))
                mx.eval(q,k,v)
                for mode in a.modes:
                    rows.append(dict(layer=i+1,mode=mode,shape=q.shape,**bench(lambda:dispatch(q,k,v,"base"),lambda:dispatch(q,k,v,mode))))
                del q,k,v,inp
            y=block(y,c,s);mx.eval(y)
    print(json.dumps(dict(input=a.input,precision=a.precision,size=a.size,aspect=a.aspect,full=a.full,rows=rows),indent=2))
if __name__=="__main__":main()
