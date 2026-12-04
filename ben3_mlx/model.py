"""Native MLX inference for the public BEN3 generator, NHWC throughout."""
import math
import mlx.core as mx
import mlx.nn as nn

def resize(x, size):
    """Bilinear interpolation, half-pixel centers, edge replication."""
    h, w = x.shape[1:3]
    oh, ow = size
    if (h, w) == (oh, ow):
        return x
    for axis, src, dst in ((1,h,oh),(2,w,ow)):
        if src == dst:
            continue
        coord = mx.clip((mx.arange(dst, dtype=mx.float32)+0.5)*src/dst-0.5,0,src-1)
        lo = mx.floor(coord).astype(mx.int32)
        hi = mx.minimum(lo+1,src-1)
        shape = [1]*4
        shape[axis] = dst
        t = (coord-lo).astype(x.dtype).reshape(shape)
        a,b = mx.take(x,lo,axis=axis),mx.take(x,hi,axis=axis)
        x = a+(b-a)*t
    return x

def rope(h,w,dtype):
    y,x = mx.meshgrid((mx.arange(h,dtype=mx.float32)+0.5)*2/h-1,
                      (mx.arange(w,dtype=mx.float32)+0.5)*2/w-1,indexing="ij")
    coords = mx.stack([y,x],axis=-1).reshape(-1,2)
    inv = 100.0 ** (-mx.arange(16,dtype=mx.float32)/16)
    angles = (2*math.pi*coords[:,:,None]*inv[None,None,:]).reshape(-1,32)
    angles = mx.concatenate([angles,angles],axis=-1)
    return mx.cos(angles).astype(dtype),mx.sin(angles).astype(dtype)

def rotate(x,c,s):
    p,t = x[:,:,:5],x[:,:,5:]
    rotated = mx.concatenate([-t[...,32:],t[...,:32]],axis=-1)
    return mx.concatenate([p,t*c+rotated*s],axis=2)

class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = mx.zeros((1,1,768))
        self.mask_token = mx.zeros((1,1,768))
        self.register_tokens = mx.zeros((1,4,768))
        self.patch_embeddings = nn.Conv2d(3,768,16,stride=16)
    def __call__(self,x):
        x=self.patch_embeddings(x)
        b,h,w,d=x.shape
        prefix=mx.broadcast_to(mx.concatenate([self.cls_token,self.register_tokens],axis=1),(b,5,d))
        return mx.concatenate([prefix,x.reshape(b,h*w,d)],axis=1)

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj=nn.Linear(768,768)
        self.k_proj=nn.Linear(768,768,bias=False)
        self.v_proj=nn.Linear(768,768)
        self.o_proj=nn.Linear(768,768)
    def __call__(self,x,c,s):
        b,n,d=x.shape
        def heads(v): return v.reshape(b,n,12,64).transpose(0,2,1,3)
        q,k,v=heads(self.q_proj(x)),heads(self.k_proj(x)),heads(self.v_proj(x))
        z=mx.fast.scaled_dot_product_attention(rotate(q,c,s),rotate(k,c,s),v,scale=0.125)
        return self.o_proj(z.transpose(0,2,1,3).reshape(b,n,d))

class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambda1=mx.ones((768,))
    def __call__(self,x): return x*self.lambda1

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj=nn.Linear(768,3072)
        self.down_proj=nn.Linear(3072,768)
    def __call__(self,x): return self.down_proj(nn.gelu(self.up_proj(x)))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(768,eps=1e-5)
        self.norm2=nn.LayerNorm(768,eps=1e-5)
        self.attention=Attention()
        self.layer_scale1=Scale()
        self.layer_scale2=Scale()
        self.mlp=MLP()
    def __call__(self,x,c,s):
        x=x+self.layer_scale1(self.attention(self.norm1(x),c,s))
        return x+self.layer_scale2(self.mlp(self.norm2(x)))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings=Embeddings()
        self.layer=[Block() for _ in range(12)]
        self.norm=nn.LayerNorm(768,eps=1e-5)
    def __call__(self,x):
        h,w=x.shape[1]//16,x.shape[2]//16
        x=self.embeddings(x)
        c,s=rope(h,w,x.dtype)
        features=[]
        # Upstream uses hidden_states[2,5,8,11], including the input at index 0.
        for i,layer in enumerate(self.layer[:11],1):
            x=layer(x,c,s)
            if i in (2,5,8,11):
                features.append(x[:,5:].reshape(x.shape[0],h,w,768))
        return features

class Pointwise(nn.Conv2d):
    """Stride-one NHWC 1x1 projection with the original weight layout."""
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, 1)
        self.use_gemm = True

    def __call__(self, x):
        # Rectangular grids showed higher peak allocation in paired tests.
        if not self.use_gemm or x.shape[1] != x.shape[2]:
            return super().__call__(x)
        y = x @ self.weight[:, 0, 0, :].T
        return y + self.bias


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(256,256,3,padding=1)
        self.conv2=nn.Conv2d(256,256,3,padding=1)
        self.bn1=nn.BatchNorm(256)
        self.bn2=nn.BatchNorm(256)
        self.stripe_rows=0
    def full(self,x):
        return x+self.bn2(self.conv2(nn.relu(self.bn1(self.conv1(nn.relu(x))))))
    def __call__(self,x):
        rows=self.stripe_rows
        height=x.shape[1]
        if not rows or height<=rows:
            return self.full(x)
        # The two 3x3 convolutions have a two-row receptive-field halo.
        # Keep the full residual computation inside each stripe.
        pieces=[]
        for start in range(0,height,rows):
            end=min(start+rows,height)
            lo=max(0,start-2)
            hi=min(height,end+2)
            y=self.full(x[:,lo:hi])[:,start-lo:end-lo]
            mx.eval(y)
            pieces.append(y)
        return mx.concatenate(pieces,axis=1)

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.out_conv=Pointwise(256,256)
        self.resConfUnit1=Residual()
        self.resConfUnit2=Residual()
    def __call__(self,x,skip=None,size=None):
        if skip is not None:
            x=x+self.resConfUnit1(skip)
        x=self.resConfUnit2(x)
        return self.out_conv(resize(x,size or (x.shape[1]*2,x.shape[2]*2)))

class Scratch(nn.Module):
    def __init__(self):
        super().__init__()
        for i,c in enumerate((256,512,1024,1024),1):
            setattr(self,f"layer{i}_rn",nn.Conv2d(c,256,3,padding=1,bias=False))
            setattr(self,f"refinenet{i}",Fusion())

class MaskHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_conv1=nn.Conv2d(256,128,3,padding=1)
        self.upsample_2x=[nn.ConvTranspose2d(128,64,4,stride=2,padding=1),nn.ReLU(),
                          nn.Conv2d(64,64,3,padding=1),nn.ReLU()]
        self.stripe_rows=0
        self.mask_heads=[[nn.Conv2d(64,32,3,padding=1),nn.ReLU(),Pointwise(32,1)] for _ in range(3)]
    def features(self,x,size):
        x=self.output_conv1(x)
        for layer in self.upsample_2x: x=layer(x)
        return resize(x,size)
    def __call__(self,x,size):
        h,w=x.shape[1:3]
        rows=self.stripe_rows
        if not rows or h<=rows or tuple(size)!=(2*h,2*w):
            return self._all(x,size)
        pieces=[]
        for start in range(0,h,rows):
            end=min(start+rows,h)
            lo=max(0,start-3)
            hi=min(h,end+3)
            z=self._all(x[:,lo:hi],(2*(hi-lo),2*w))
            z=z[:,2*(start-lo):2*(end-lo)]
            mx.eval(z)
            pieces.append(z)
        return mx.concatenate(pieces,axis=1)

    def _all(self,x,size):
        x=self.features(x,size)
        # Packing the first three 3x3 convolutions reduces launches and
        # temporary allocations for the normal single-image square path.
        # Keep separate heads for memory-bounded and other grid/batch paths.
        if not self.stripe_rows and x.shape[0]==1 and x.shape[1]==x.shape[2]:
            weight=mx.concatenate([head[0].weight for head in self.mask_heads],axis=0)
            bias=mx.concatenate([head[0].bias for head in self.mask_heads],axis=0)
            z=nn.relu(mx.conv2d(x,weight,padding=1)+bias)
            return mx.concatenate([head[2](z[...,32*i:32*(i+1)])
                                   for i,head in enumerate(self.mask_heads)],axis=-1)
        return self._all_separate(x)

    def _all_separate(self,x):
        masks=[]
        for head in self.mask_heads:
            z=x
            for layer in head: z=layer(z)
            masks.append(z)
        return mx.concatenate(masks,axis=-1)
    def selected(self,x,size,indices):
        choices=indices.tolist()
        h,w=x.shape[1:3]
        rows=self.stripe_rows
        if not rows or h<=rows or tuple(size)!=(2*h,2*w):
            return self._selected(x,size,choices)
        # The stride-2 transpose convolution and three surrounding 3x3
        # convolutions require three input rows of halo at each boundary.
        # Crop only after the entire selected mask path has been evaluated.
        pieces=[]
        for start in range(0,h,rows):
            end=min(start+rows,h)
            lo=max(0,start-3)
            hi=min(h,end+3)
            z=self._selected(x[:,lo:hi],(2*(hi-lo),2*w),choices)
            z=z[:,2*(start-lo):2*(end-lo)]
            mx.eval(z)
            pieces.append(z)
        return mx.concatenate(pieces,axis=1)

    def _selected(self,x,size,choices):
        x=self.features(x,size)
        # Compute only the chosen head; group same-head samples for batching.
        if len(set(choices))==1:
            for layer in self.mask_heads[choices[0]]: x=layer(x)
            return x
        outputs=[]
        for i,choice in enumerate(choices):
            z=x[i:i+1]
            for layer in self.mask_heads[choice]: z=layer(z)
            outputs.append(z)
        return mx.concatenate(outputs,axis=0)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projects=[Pointwise(768,c) for c in (256,512,1024,1024)]
        self.resize_layers=[nn.ConvTranspose2d(256,256,4,stride=4),
                            nn.ConvTranspose2d(512,512,2,stride=2),
                            nn.Identity(),nn.Conv2d(1024,1024,3,stride=2,padding=1)]
        self.scratch=Scratch()
        self.mask_head=MaskHead()
        self.classifier_head=[nn.Identity(),nn.Identity(),nn.Linear(256,64),nn.ReLU(),nn.Linear(64,3)]
        self.chunked_pool=False
    def decode(self,features):
        s=self.scratch
        a,b,c,d=[getattr(s,f"layer{i+1}_rn")(r(p(f))) for i,(r,p,f) in enumerate(zip(self.resize_layers,self.projects,features))]
        x=s.refinenet4(d,size=c.shape[1:3])
        x=s.refinenet3(x,c,size=b.shape[1:3])
        x=s.refinenet2(x,b,size=a.shape[1:3])
        x=s.refinenet1(x,a)
        if self.chunked_pool and x.dtype==mx.float16 and x.shape[1]>32:
            # Sum in FP32 in bounded row groups, rather than casting the
            # entire high-resolution feature map to FP32 at once.
            sums=[mx.sum(x[:,i:i+32].astype(mx.float32),axis=(1,2))
                  for i in range(0,x.shape[1],32)]
            cls=(mx.sum(mx.stack(sums),axis=0)/(x.shape[1]*x.shape[2])).astype(x.dtype)
        else:
            cls=mx.mean(x.astype(mx.float32),axis=(1,2)).astype(x.dtype)
        for layer in self.classifier_head[2:]: cls=layer(cls)
        return x,cls
    def __call__(self,features,size):
        x,cls=self.decode(features)
        return self.mask_head(x,size),cls
    def selected(self,features,size):
        x,cls=self.decode(features)
        indices=mx.argmax(cls,axis=-1)
        return self.mask_head.selected(x,size,indices)

class BEN3Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder()
        self.seg_head=Decoder()
    def __call__(self,x):
        return self.seg_head(self.encoder(x),x.shape[1:3])
    def selected(self,x):
        return self.seg_head.selected(self.encoder(x),x.shape[1:3])
    def prune_unused(self):
        """Drop tensors unreachable in public generator inference.

        Call only after strictly validating the complete source checkpoint.
        The full architecture is retained by the exporter.
        """
        del self.encoder.layer[11:]
        self.encoder.norm=nn.Identity()
        if hasattr(self.encoder.embeddings,"mask_token"):
            del self.encoder.embeddings.mask_token
        # The deepest fusion receives no skip tensor.
        self.seg_head.scratch.refinenet4.resConfUnit1=nn.Identity()
