"""Fused source-resolution alpha reconstruction (not model-grid inference)."""
import mlx.core as mx
import numpy as np
from .model import resize

_KERNEL=None

def _kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL=mx.fast.metal_kernel(name="ben3_output_alpha",input_names=["alpha","yl","yh","yt","xl","xh","xt","dims"],output_names=["out"],source="""
#pragma clang fp contract(off)
uint i=thread_position_in_grid.x;
uint width=dims[0], ow=dims[1], oh=dims[2];
if (i>=ow*oh) return;
uint y=i/ow, x=i%ow;
float a=float(alpha[yl[y]*width+xl[x]]);
float b=float(alpha[yh[y]*width+xl[x]]);
float c=float(alpha[yl[y]*width+xh[x]]);
float d=float(alpha[yh[y]*width+xh[x]]);
float l=a+(b-a)*yt[y];
float r=c+(d-c)*yt[y];
float v=metal::clamp(l+(r-l)*xt[x],0.0f,1.0f);
out[i]=QUANTIZE ? O(metal::rint(v*255.0f)) : O(v);
""")
    return _KERNEL

def _fused_alpha(mask,size,quantize):
    """Reconstruct one HWC alpha map as source-resolution HW float32 or uint8."""
    h,w=mask.shape[:2];oh,ow=size
    def coords(src,dst):
        if src==dst:
            i=mx.arange(dst,dtype=mx.int32)
            return i,i,mx.zeros((dst,),dtype=mx.float32)
        coord=mx.clip((mx.arange(dst,dtype=mx.float32)+.5)*src/dst-.5,0,src-1)
        lo=mx.floor(coord).astype(mx.int32)
        return lo,mx.minimum(lo+1,src-1),(coord-lo).astype(mx.float32)
    dtype=mx.uint8 if quantize else mx.float32
    return np.array(_kernel()(inputs=[mask,*coords(h,oh),*coords(w,ow),mx.array([w,ow,oh],dtype=mx.uint32)],
        template=[("O",dtype),("QUANTIZE",int(quantize))],grid=(oh*ow,1,1),threadgroup=(256,1,1),
        output_shapes=[size],output_dtypes=[dtype])[0])

def reconstruct_alpha(mask,size,quantize):
    # Small outputs already cost roughly a millisecond with standard MLX.
    # Use the fused kernel for large outputs, where intermediates dominate.
    if (size[0]*size[1]>=4_000_000 and mx.metal.is_available()
            and mx.default_device()==mx.gpu):
        return _fused_alpha(mask,size,quantize)
    alpha=mx.clip(resize(mask[None].astype(mx.float32),size),0,1)[0,:,:,0]
    return np.array(mx.round(alpha*255).astype(mx.uint8) if quantize else alpha)
