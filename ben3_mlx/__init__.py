"""BEN3 background removal with MLX."""
from pathlib import Path
from itertools import islice,groupby
import numpy as np
from PIL import Image, ImageOps
import cv2
import mlx.core as mx
from .model import BEN3Model,Pointwise,Residual,resize
from .refine import refine_alpha
from .decontaminate import decontaminate_rgb

REPO="kikuta/BEN3-MLX"
REVISION="06c94174e49bfec41a15298fcfc3ff79d2d185d1"

def load_weights(model, path, dtype, *, prune=False):
    source,metadata=mx.load(str(path),return_metadata=True)
    layout=metadata.get("ben3_layout")
    if layout is not None and layout!="mlx-nhwc-v1":
        raise ValueError(f"Unsupported BEN3 layout: {layout}")
    native=layout=="mlx-nhwc-v1"
    weights={}
    for key,value in source.items():
        if key.endswith(".num_batches_tracked"): continue
        key=key.replace("encoder.encoder.layer.","encoder.layer.").replace("encoder.model.layer.","encoder.layer.").replace("encoder.layers.","encoder.layer.")
        if value.ndim==4 and not native:
            if key.startswith(("seg_head.resize_layers.0.","seg_head.resize_layers.1.","seg_head.mask_head.upsample_2x.0.")):
                value=value.transpose(1,2,3,0)
            else:
                value=value.transpose(0,2,3,1)
        if key in weights: raise ValueError(f"Duplicate key: {key}")
        weights[key]=value.astype(dtype)
    model.load_weights(list(weights.items()),strict=True)
    model.eval()
    if prune:
        model.prune_unused()
    mx.eval(model.parameters())
    return model

def consensus_alpha(masks,logits):
    """Average only hypotheses agreeing globally with the classifier choice.

    Decisions are made on the model grid, independently for each sample.
    Disagreement is measured in float32 to avoid half-precision reductions.
    The original classifier choice is always included. Output is float32.
    """
    a=masks.astype(mx.float32)
    indices=mx.argmax(logits,axis=-1).reshape(-1,1,1,1)
    base=mx.take_along_axis(a,indices,axis=-1)
    diff=mx.mean(mx.abs(a-base),axis=(1,2))
    fg=a>.5
    ref=base>.5
    intersection=mx.sum(fg&ref,axis=(1,2))
    union=mx.sum(fg|ref,axis=(1,2))
    iou=mx.where(union==0,1,intersection.astype(mx.float32)/mx.maximum(union,1))
    accepted=(diff<.015)&(iou>.95)
    accepted=accepted|(mx.arange(3)[None,:]==indices.reshape(-1,1))
    weights=accepted.astype(mx.float32)
    return mx.sum(a*weights[:,None,None,:],axis=-1,keepdims=True)/mx.sum(weights,axis=-1).reshape(-1,1,1,1)


class BEN3:
    def __init__(self,checkpoint=None,image_size=1024,precision="fp32",*,low_memory=False,flip_ensemble=False,refine_edges=False,aspect=False,decontaminate=False,hypothesis_ensemble=False):
        if image_size < 32 or image_size % 16:
            raise ValueError("image_size must be a multiple of 16, at least 32")
        if precision not in ("fp32","fp16"): raise ValueError("precision must be fp32 or fp16")
        if aspect and image_size % 32:
            raise ValueError("aspect mode requires image_size divisible by 32")
        self.image_size=image_size
        self.aspect=bool(aspect)
        self.dtype=mx.float32 if precision=="fp32" else mx.float16
        if checkpoint is None:
            from huggingface_hub import hf_hub_download
            checkpoint=hf_hub_download(REPO,f"model.{precision}.safetensors",revision=REVISION)
        self.model=load_weights(BEN3Model(),Path(checkpoint),self.dtype,prune=True)
        self.low_memory=bool(low_memory)
        self.flip_ensemble=bool(flip_ensemble)
        self.refine_edges=bool(refine_edges)
        self.decontaminate=bool(decontaminate)
        self.hypothesis_ensemble=bool(hypothesis_ensemble)
        if self.low_memory:
            self.model.seg_head.chunked_pool=True
            self.model.seg_head.mask_head.stripe_rows=256
            for _, module in self.model.named_modules():
                if isinstance(module,Residual):
                    module.stripe_rows=64
                elif isinstance(module,Pointwise):
                    module.use_gemm=False
    @classmethod
    def from_pretrained(cls,repo_id,*,revision=None,image_size=1024,precision="fp16",low_memory=False,flip_ensemble=False,refine_edges=False,aspect=False,decontaminate=False,hypothesis_ensemble=False):
        """Load a native BEN3 MLX model repository from Hugging Face."""
        if precision not in ("fp32","fp16"):
            raise ValueError("precision must be fp32 or fp16")
        from huggingface_hub import hf_hub_download
        checkpoint=hf_hub_download(repo_id,f"model.{precision}.safetensors",revision=revision)
        return cls(checkpoint,image_size,precision,low_memory=low_memory,flip_ensemble=flip_ensemble,refine_edges=refine_edges,aspect=aspect,decontaminate=decontaminate,hypothesis_ensemble=hypothesis_ensemble)
    def input_shape(self, size):
        """Return (height, width) of the model grid for an oriented image."""
        w,h=size
        if not self.aspect:
            return self.image_size,self.image_size
        scale=self.image_size/max(w,h)
        # Cap distortion reduction to a conservative 75% short-side floor.
        floor=max(32,((self.image_size*3+127)//128)*32)
        return max(floor,round(h*scale/32)*32),max(floor,round(w*scale/32)*32)

    @staticmethod
    def _oriented_size(im):
        w,h=im.size
        return (h,w) if im.getexif().get(274) in (5,6,7,8) else (w,h)

    def preprocess(self,images):
        rgb=[]
        grid=None
        for im in images:
            im=ImageOps.exif_transpose(im).convert("RGB")
            shape=self.input_shape(im.size)
            if grid is not None and shape!=grid:
                raise ValueError("preprocess requires a common model grid; use iter_inference for mixed shapes")
            grid=shape
            h,w=shape
            rgb.append(cv2.resize(np.asarray(im),(w,h),interpolation=cv2.INTER_LANCZOS4))
        if not rgb:
            raise ValueError("preprocess requires a nonempty batch")
        x=mx.array(np.stack(rgb),dtype=mx.float32)/255
        return ((x-mx.array([.485,.456,.406]))/mx.array([.229,.224,.225])).astype(self.dtype)
    def forward_hypotheses(self,x):
        """Return all three soft alpha masks (NHWC) and classifier logits.

        x is normalized NHWC model input; no flip ensemble or source-resolution
        processing is applied. Low-memory mode also bounds the all-head path.
        """
        masks,logits=self.model(x)
        return mx.sigmoid(masks),logits

    def _forward_once(self,x):
        if not self.hypothesis_ensemble:
            return mx.sigmoid(self.model.selected(x))
        masks,logits=self.forward_hypotheses(x)
        return consensus_alpha(masks,logits)

    def forward(self,x):
        alpha=self._forward_once(x)
        if not self.flip_ensemble:
            return alpha
        mx.eval(alpha)
        flipped=self._forward_once(x[:,:,::-1,:])[:,:,::-1,:]
        return (alpha.astype(mx.float32)+flipped.astype(mx.float32))*0.5
    def iter_masks(self,images,batch_size=1):
        """Yield (oriented source image, uint8 alpha), at most one batch in memory."""
        if batch_size < 1: raise ValueError("batch_size must be positive")
        source=iter(images)
        while True:
            batch=list(islice(source,batch_size))
            if not batch:
                return
            if self.aspect:
                # Group only consecutive equal grids to preserve stream order
                # and the existing bound on decoded frames.
                groups=(list(g) for _,g in groupby(batch,key=lambda im:self.input_shape(self._oriented_size(im))))
            else:
                groups=(batch,)
            for group in groups:
                masks=self.forward(self.preprocess(group))
                mx.eval(masks)
                for im,mask in zip(group,masks):
                    oriented=ImageOps.exif_transpose(im)
                    w,h=oriented.size
                    alpha=mx.clip(resize(mask[None].astype(mx.float32),(h,w)),0,1)
                    if self.refine_edges:
                        refined=refine_alpha(np.asarray(oriented.convert("RGB")),
                                             np.array(alpha[0,:,:,0]))
                        output=np.rint(refined*255).astype(np.uint8)
                    else:
                        output=np.array(mx.round(alpha[0,:,:,0]*255).astype(mx.uint8))
                    yield oriented,output
                del masks
            del batch

    def iter_inference(self,images,batch_size=1):
        """Yield original-resolution RGBA images without retaining previous frames."""
        for im,mask in self.iter_masks(images,batch_size):
            rgba=Image.fromarray(decontaminate_rgb(np.asarray(im.convert("RGB")),mask)).convert("RGBA") if self.decontaminate else im.convert("RGBA")
            rgba.putalpha(Image.fromarray(mask))
            yield rgba

    def predict_masks(self,images,batch_size=1):
        return [mask for _,mask in self.iter_masks(images,batch_size)]

    def inference(self,images,batch_size=1):
        single=isinstance(images,Image.Image)
        items=[images] if single else images
        foregrounds=list(self.iter_inference(items,batch_size))
        return foregrounds[0] if single else foregrounds
