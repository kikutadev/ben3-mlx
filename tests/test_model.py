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
    from ben3_mlx.model import Residual
    weights=Path("weights/ben3.safetensors")
    if not weights.exists(): pytest.skip("local checkpoint required")
    model=BEN3(weights,64,precision="fp16",low_memory=True)
    assert all(m.stripe_rows==64 for _,m in model.model.named_modules() if isinstance(m,Residual))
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
