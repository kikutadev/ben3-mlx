import numpy as np
import mlx.core as mx
import pytest
from PIL import Image
from ben3_mlx.model import resize, rope, rotate, BEN3Model
from ben3_mlx import BEN3
from pathlib import Path

def test_resize():
    x=mx.array([[[[0.],[2.]],[[4.],[6.]]]])
    expected=np.array([[0,1,2],[2,3,4],[4,5,6]],dtype=np.float32)
    np.testing.assert_allclose(np.array(resize(x,(3,3)))[0,:,:,0],expected,atol=1e-6)

def test_rope_prefix():
    x=mx.ones((1,12,9,64))
    c,s=rope(2,2,mx.float32)
    y=rotate(x,c,s)
    assert y.shape==x.shape
    np.testing.assert_array_equal(np.array(y[:,:,:5]),np.array(x[:,:,:5]))
    np.testing.assert_allclose(np.array(c*c+s*s),1,atol=1e-6)

def test_model():
    model=BEN3Model()
    model.eval()
    a,b=model(mx.zeros((1,32,48,3)))
    mx.eval(a,b)
    assert a.shape==(1,32,48,3)
    assert b.shape==(1,3)
    assert bool(mx.all(mx.isfinite(a)).item())

def test_weights_and_batch():
    weights=Path("weights/ben3.safetensors")
    if not weights.exists(): pytest.skip("local checkpoint required")
    model=BEN3(weights,64)
    images=[Image.new("RGB",(23,41),"red"),Image.new("RGB",(37,19),"blue")]
    result=model.inference(images,batch_size=2)
    assert [im.size for im in result]==[im.size for im in images]
    assert all(im.mode=="RGBA" for im in result)
    assert model.predict_masks([])==[]

def test_striped_residual():
    from ben3_mlx.model import Residual
    block=Residual()
    block.eval()
    x=mx.random.normal((2,19,17,256))
    full=block(x)
    block.stripe_rows=6
    striped=block(x)
    np.testing.assert_allclose(np.array(full),np.array(striped),atol=2e-5,rtol=2e-5)

def test_low_memory_configuration():
    from ben3_mlx.model import Pointwise, Residual
    weights=Path("weights/ben3.safetensors")
    if not weights.exists(): pytest.skip("local checkpoint required")
    model=BEN3(weights,64,precision="fp16",low_memory=True)
    assert all(m.stripe_rows==64 for _,m in model.model.named_modules() if isinstance(m,Residual))
    assert all(not m.use_gemm for _,m in model.model.named_modules() if isinstance(m,Pointwise))
    assert model.inference(Image.new("RGB",(32,40))).mode=="RGBA"

def test_prune_unused_preserves_both_paths():
    model=BEN3Model()
    model.eval()
    x=mx.random.normal((1,32,48,3))
    before,cls=model(x)
    selected=model.selected(x)
    mx.eval(before,cls,selected)
    model.prune_unused()
    after,cls_after=model(x)
    np.testing.assert_array_equal(np.array(before),np.array(after))
    np.testing.assert_array_equal(np.array(cls),np.array(cls_after))
    np.testing.assert_array_equal(np.array(selected),np.array(model.selected(x)))
    assert len(model.encoder.layer)==11

def test_chunked_classifier_pool():
    from ben3_mlx.model import Decoder
    model=Decoder()
    model.eval()
    model.set_dtype(mx.float16)
    features=[mx.random.normal((1,9,9,768)).astype(mx.float16) for _ in range(4)]
    _,a=model.decode(features)
    mx.eval(a)
    model.chunked_pool=True
    _,b=model.decode(features)
    np.testing.assert_allclose(np.array(a),np.array(b),atol=1e-3,rtol=1e-3)

def test_flip_ensemble():
    weights=Path("weights/ben3.safetensors")
    if not weights.exists(): pytest.skip("local checkpoint required")
    model=BEN3(weights,64,precision="fp16")
    x=model.preprocess([Image.new("RGB",(37,23),"blue")])
    a=model.forward(x)
    b=model.forward(x[:,:,::-1,:])[:,:,::-1,:]
    expected=(a.astype(mx.float32)+b.astype(mx.float32))*0.5
    model.flip_ensemble=True
    np.testing.assert_array_equal(np.array(expected),np.array(model.forward(x)))

def test_refine_alpha_stripe_boundaries():
    import cv2
    from ben3_mlx.refine import refine_alpha
    rng=np.random.default_rng(13)
    rgb=rng.integers(0,256,(530,173,3),dtype=np.uint8)
    alpha=rng.random((530,173),dtype=np.float32)
    alpha[:20]=0
    alpha[-20:]=1
    I=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    r=2
    def box(x):return cv2.boxFilter(x,-1,(5,5),normalize=True,borderType=cv2.BORDER_REFLECT)
    mi,mp=box(I),box(alpha)
    a=(box(I*alpha)-mi*mp)/(np.maximum(box(I*I)-mi*mi,0)+.001)
    q=np.clip(box(a)*I+box(mp-a*mi),0,1)
    band=cv2.dilate(((alpha>.02)&(alpha<.98)).astype(np.uint8),None,iterations=r).astype(bool)
    expected=np.where(band,q,alpha)
    np.testing.assert_allclose(refine_alpha(rgb,alpha),expected,atol=2e-6)
    for value in (0,1):
        flat=np.full_like(alpha,value)
        np.testing.assert_array_equal(refine_alpha(rgb,flat),flat)

def test_refine_edges_inference():
    weights=Path("weights/ben3.safetensors")
    if not weights.exists(): pytest.skip("local checkpoint required")
    model=BEN3(weights,64,precision="fp16",refine_edges=True)
    im=Image.new("RGB",(41,37),"red")
    out=model.inference(im)
    assert out.size==im.size and out.mode=="RGBA"

def test_aspect_shapes_and_mixed_batch():
    weights=Path("weights/ben3.safetensors")
    if not weights.exists(): pytest.skip("local checkpoint required")
    model=BEN3(weights,128,precision="fp16",aspect=True)
    assert model.input_shape((300,100))==(96,128)
    assert model.input_shape((100,300))==(128,96)
    assert model.input_shape((100,100))==(128,128)
    images=[Image.new("RGB",s) for s in [(60,20),(20,60),(30,30),(90,30),(60,20)]]
    result=model.inference(images,batch_size=3)
    assert [im.size for im in result]==[im.size for im in images]
    assert all(im.mode=="RGBA" for im in result)
    with pytest.raises(ValueError):
        model.preprocess(images)
    with pytest.raises(ValueError):
        BEN3(weights,80,aspect=True)

def test_aspect_exif_orientation():
    weights=Path("weights/ben3.safetensors")
    if not weights.exists():pytest.skip("local checkpoint required")
    model=BEN3(weights,128,precision="fp16",aspect=True)
    im=Image.new("RGB",(60,20),"red")
    im.getexif()[274]=6
    other=Image.new("RGB",(20,60),"blue")
    assert model.preprocess([im,other]).shape==(2,128,96,3)
    result=model.inference([im,other],batch_size=2)
    assert [x.size for x in result]==[(20,60),(20,60)]

@pytest.mark.parametrize("dtype",[mx.float32,mx.float16])
def test_striped_selected_mask_head(dtype):
    from ben3_mlx.model import MaskHead
    head=MaskHead()
    head.eval()
    head.set_dtype(dtype)
    x=mx.random.normal((2,19,13,256)).astype(dtype)
    choices=mx.array([0,2])
    for size in [(38,26),(40,30)]:
        head.stripe_rows=0
        expected=head.selected(x,size,choices)
        head.stripe_rows=7
        actual=head.selected(x,size,choices)
        tol=2e-5 if dtype==mx.float32 else 2e-3
        np.testing.assert_allclose(np.array(actual),np.array(expected),atol=tol,rtol=tol)

def test_decontamination_preserves_confident_pixels_and_alpha():
    from ben3_mlx.decontaminate import decontaminate_rgb
    rgb=np.zeros((300,320,3),np.uint8)
    rgb[:]=[20,180,40]
    alpha=np.zeros((300,320),np.uint8)
    alpha[50:250,50:270]=255
    alpha[80:220,40:50]=128
    rgb[alpha==255]=[200,40,150]
    rgb[alpha==128]=[110,110,95]
    z=decontaminate_rgb(rgb,alpha)
    np.testing.assert_array_equal(z[alpha==0],rgb[alpha==0])
    np.testing.assert_array_equal(z[alpha==255],rgb[alpha==255])
    assert z[150,42,0]>rgb[150,42,0]
    assert z[150,42,1]<rgb[150,42,1]
    assert z.shape==rgb.shape and z.dtype==np.uint8
    np.testing.assert_array_equal(decontaminate_rgb(rgb,np.full_like(alpha,255)),rgb)

def test_consensus_rejects_disagreeing_hypothesis():
    from ben3_mlx import consensus_alpha
    a=np.zeros((2,16,16,3),np.float32)
    a[:,4:12,4:12,0]=.9
    a[:,4:12,4:12,1]=.87
    a[:,:,:,2]=.95
    logits=mx.array([[1.,0.,0.],[0.,0.,1.]])
    result=np.array(consensus_alpha(mx.array(a),logits))
    np.testing.assert_allclose(result[0,...,0],a[0,...,:2].mean(-1),atol=1e-6)
    np.testing.assert_array_equal(result[1,...,0],a[1,...,2])


def test_hypothesis_forward_striped():
    weights=Path("weights/ben3.safetensors")
    if not weights.exists():pytest.skip("local checkpoint required")
    model=BEN3(weights,128,precision="fp16",low_memory=True,hypothesis_ensemble=True)
    x=model.preprocess([Image.new("RGB",(43,51),"blue")])
    head=model.model.seg_head.mask_head
    head.stripe_rows=0
    masks,logits=model.forward_hypotheses(x)
    assert masks.shape==(1,128,128,3) and logits.shape==(1,3)
    head.stripe_rows=17
    a,b=model.forward_hypotheses(x)
    np.testing.assert_allclose(np.array(a),np.array(masks),atol=.004,rtol=.004)
    np.testing.assert_array_equal(np.array(b),np.array(logits))
    y=model.forward(x)
    assert y.shape==(1,128,128,1) and np.isfinite(np.array(y)).all()
    assert model.inference(Image.new("RGB",(43,51),"blue")).size==(43,51)


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("channels", [(768,256), (256,256), (32,1)])
@pytest.mark.parametrize("spatial", [(13,13), (13,19)])
def test_pointwise_projection(dtype, channels, spatial):
    import mlx.nn as nn
    from ben3_mlx.model import Pointwise
    layer = Pointwise(*channels)
    layer.set_dtype(dtype)
    x = mx.random.normal((2, *spatial, channels[0])).astype(dtype)
    expected = nn.Conv2d.__call__(layer, x)
    actual = layer(x)
    np.testing.assert_allclose(np.array(actual), np.array(expected),
                               atol=2e-3 if dtype == mx.float16 else 2e-5,
                               rtol=2e-3 if dtype == mx.float16 else 2e-5)


@pytest.mark.parametrize("dtype",[mx.float16,mx.float32])
@pytest.mark.parametrize("batch,h,w,striped",[(1,19,19,False),(2,19,19,False),
                                             (1,19,13,False),(1,19,19,True)])
def test_packed_mask_heads(dtype,batch,h,w,striped):
    from ben3_mlx.model import MaskHead
    head=MaskHead()
    head.set_dtype(dtype)
    head.stripe_rows=7 if striped else 0
    x=mx.random.normal((batch,h,w,256)).astype(dtype)
    size=(2*h,2*w)
    features=head.features(x,size)
    expected=head._all_separate(features)
    actual=head._all(x,size)
    np.testing.assert_allclose(np.array(actual),np.array(expected),
                               atol=2e-3 if dtype==mx.float16 else 2e-5,
                               rtol=2e-3 if dtype==mx.float16 else 2e-5)


@pytest.mark.parametrize("dtype",[mx.float16,mx.float32])
@pytest.mark.parametrize("src,dst",[((17,23),(41,53)),((17,23),(9,7)),
    ((17,23),(17,23)),((17,23),(17,51)),((17,23),(42,23)),
    ((1,13),(21,1)),((1,1),(5,7)),((127,97),(1081,1923))])
def test_fused_alpha_reconstruction(dtype,src,dst):
    from ben3_mlx.output import _fused_alpha as reconstruct_alpha
    rng=np.random.default_rng(34)
    x=mx.array(rng.uniform(-.1,1.1,(*src,1)).astype(np.float32)).astype(dtype)
    ref=mx.clip(resize(x[None].astype(mx.float32),dst),0,1)[0,:,:,0]
    np.testing.assert_array_equal(reconstruct_alpha(x,dst,False),np.array(ref))
    np.testing.assert_array_equal(reconstruct_alpha(x,dst,True),
                                  np.array(mx.round(ref*255).astype(mx.uint8)))


def test_fused_alpha_ties():
    from ben3_mlx.output import _fused_alpha as reconstruct_alpha
    x=mx.array((np.arange(255,dtype=np.float32)+.5).reshape(1,255,1)/255)
    np.testing.assert_array_equal(reconstruct_alpha(x,(1,255),True),
                                  np.array(mx.round(x[:,:,0]*255).astype(mx.uint8)))

def test_output_dispatch_cpu_and_large_gpu():
    from ben3_mlx.output import reconstruct_alpha
    x=mx.array(np.random.default_rng(17).random((37,51,1),dtype=np.float32))
    size=(2001,2003)
    ref=mx.round(mx.clip(resize(x[None],size),0,1)[0,:,:,0]*255).astype(mx.uint8)
    expected=np.array(ref)
    np.testing.assert_array_equal(reconstruct_alpha(x,size,True),expected)
    with mx.stream(mx.cpu):
        # Explicit CPU default exercises the portable fallback.
        prior=mx.default_device()
        try:
            mx.set_default_device(mx.cpu)
            cpu_ref=np.array(mx.round(mx.clip(resize(x[None],size),0,1)[0,:,:,0]*255).astype(mx.uint8))
            np.testing.assert_array_equal(reconstruct_alpha(x,size,True),cpu_ref)
        finally:
            mx.set_default_device(prior)


@pytest.mark.parametrize("case",["dense","flat","sparse","seams","edges"])
def test_sparse_refinement_exact(case):
    from ben3_mlx.refine import refine_alpha
    from bench_sparse_refine import reference_refine
    rng=np.random.default_rng(42)
    h,w=2049,2051
    rgb=rng.integers(0,256,(h,w,3),dtype=np.uint8)
    alpha=np.zeros((h,w),np.float32)
    if case=="dense":
        alpha=rng.random((h,w),dtype=np.float32)
    elif case=="sparse":
        alpha[238:270,490:537]=.5
        alpha[1000:1200,1530:1544]=.8
    elif case=="seams":
        alpha[::256,:]=.4
        alpha[:,::512]=.6
    elif case=="edges":
        alpha[:10,:20]=.5
        alpha[-12:,-15:]=.3
        alpha[-1,:]=.8
    np.testing.assert_array_equal(refine_alpha(rgb,alpha),reference_refine(rgb,alpha))


@pytest.mark.parametrize("case",["flat","opaque","dense","sparse","seams","edges"])
def test_sparse_decontamination_exact(case):
    from ben3_mlx.decontaminate import decontaminate_rgb
    from bench_sparse_color import reference_decontaminate
    rng=np.random.default_rng(43)
    h,w=2049,2051
    rgb=rng.integers(0,256,(h,w,3),dtype=np.uint8)
    # Include uniform background regions, so the correction actually activates.
    rgb[:h//2]=[70,150,210]
    alpha=np.zeros((h,w),np.uint8)
    if case=="opaque":
        alpha[:]=255
    elif case=="dense":
        alpha=rng.integers(0,256,(h,w),dtype=np.uint8)
    elif case=="sparse":
        alpha[238:270,490:537]=128
        alpha[1000:1200,1530:1544]=200
    elif case=="seams":
        alpha[::256,:]=80
        alpha[:,::512]=160
    elif case=="edges":
        alpha[:10,:20]=128
        alpha[-12:,-15:]=76
        alpha[-1,:]=200
    np.testing.assert_array_equal(decontaminate_rgb(rgb,alpha),reference_decontaminate(rgb,alpha))
