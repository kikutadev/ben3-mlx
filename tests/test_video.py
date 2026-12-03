import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from ben3_mlx import BEN3
from ben3_mlx.video import segment_video


def test_iterator_bounds():
    weights=Path("weights/ben3.safetensors")
    if not weights.exists():pytest.skip("local weights required")
    model=BEN3(weights,64,precision="fp16")
    seen=[]
    def inputs():
        for i in range(5):
            seen.append(i)
            yield Image.new("RGB",(23+i,17),(i*30,10,10))
    stream=model.iter_inference(inputs(),batch_size=2)
    assert next(stream).size==(23,17)
    assert seen==[0,1]
    assert next(stream).size==(24,17)
    assert seen==[0,1]
    assert [im.size for im in stream]==[(25,17),(26,17),(27,17)]
    assert seen==list(range(5))


@pytest.mark.skipif(not shutil.which("ffmpeg"),reason="ffmpeg required")
@pytest.mark.parametrize("suffix",[".mov",".mkv"])
def test_video_lossless(tmp_path,suffix):
    import cv2
    source=tmp_path/"source.mov"
    output=tmp_path/("output"+suffix)
    w,h=32,24
    data=np.random.default_rng(42).integers(0,256,(4,h,w,3),dtype=np.uint8)
    subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r","24","-i","pipe:0","-c:v","qtrle",str(source)],input=data.tobytes(),check=True)
    expected=[]
    class FakeModel:
        def iter_inference(self,frames,batch_size):
            for i,frame in enumerate(frames):
                arr=np.asarray(frame)
                alpha=np.full((h,w),i*61,dtype=np.uint8)
                rgba=np.dstack([arr,alpha])
                expected.append(rgba)
                yield Image.fromarray(rgba)
    assert segment_video(FakeModel(),source,output,batch_size=2)==4
    raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(output),"-f","rawvideo","-pix_fmt","rgba","pipe:1"])
    np.testing.assert_array_equal(np.frombuffer(raw,np.uint8).reshape(4,h,w,4),expected)
    cap=cv2.VideoCapture(str(output))
    assert cap.get(cv2.CAP_PROP_FPS)==24
    cap.release()
    with pytest.raises(FileExistsError):segment_video(FakeModel(),source,output)
    assert not list(tmp_path.glob(".ben3-*"))

def test_temporal_reset_and_shape():
    from ben3_mlx.temporal import TemporalAlpha
    smoother=TemporalAlpha()
    rgb=np.zeros((48,64,3),np.uint8)
    alpha=np.ones((48,64),np.float32)
    np.testing.assert_array_equal(smoother.update(rgb,alpha),alpha)
    np.testing.assert_array_equal(smoother.update(rgb,alpha),alpha)
    # Brightness discontinuity: do not blend through a cut.
    cut=255-rgb
    new=alpha*.1
    np.testing.assert_array_equal(smoother.update(cut,new),new)
    smoother.reset()
    np.testing.assert_array_equal(smoother.update(rgb,alpha),alpha)
    small=np.zeros((10,12),np.float32)
    np.testing.assert_array_equal(smoother.update(np.zeros((10,12,3),np.uint8),small),small)

def test_keyframe_reuse_exact_and_cut():
    from ben3_mlx.keyframe import KeyframeAlpha
    state=KeyframeAlpha()
    rgb=np.zeros((48,64,3),np.uint8)
    alpha=np.zeros((48,64),np.uint8);alpha[:,16:48]=255
    calls=[]
    def infer():
        calls.append(1)
        return alpha.copy()
    np.testing.assert_array_equal(state.update(rgb,infer),alpha)
    np.testing.assert_array_equal(state.update(rgb,infer),alpha)
    assert len(calls)==1 and state.exact_frames==1
    state.update(255-rgb,infer)
    assert len(calls)==2
    state.update(np.zeros((32,64,3),np.uint8),lambda:alpha[:32].copy())
    assert state.full_frames==3

def test_keyframe_reuse_bounded_age(monkeypatch):
    from ben3_mlx.keyframe import KeyframeAlpha
    state=KeyframeAlpha()
    alpha=np.zeros((48,64),np.uint8)
    monkeypatch.setattr(state,"propagate",lambda _:alpha.copy())
    for i in range(9):
        state.update(np.full((48,64,3),i,np.uint8),lambda:alpha.copy())
    assert state.full_frames==3 and state.reused_frames==6

def test_keyframe_reuse_small_occlusion():
    import cv2
    from ben3_mlx.keyframe import KeyframeAlpha
    state=KeyframeAlpha()
    rng=np.random.default_rng(22)
    rgb=cv2.GaussianBlur(rng.integers(30,180,(384,512,3),dtype=np.uint8),(7,7),0)
    alpha=np.zeros((384,512),np.uint8)
    alpha[90:290,160:350]=255
    state.update(rgb,lambda:alpha)
    for x,y,n in [(30,30,20),(100,100,10),(250,180,40)]:
        changed=rgb.copy()
        changed[y:y+n,x:x+n]=255
        assert state.propagate(state.thumbnail(changed)) is None


def test_subject_constraint_preserves_alpha_and_stripes():
    from ben3_mlx.subject import constrain_alpha
    import cv2
    rng=np.random.default_rng(17)
    a=rng.integers(0,256,(530,340),dtype=np.uint8)
    g=np.zeros_like(a,bool);g[100:400,100:230]=True;g[252:259,50:100]=True
    radius=8
    d=cv2.distanceTransform((~g).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    t=np.clip(1-d/radius,0,1)
    ref=np.rint(a*t*t*(3-2*t)).astype(np.uint8)
    z=constrain_alpha(a,g,radius)
    np.testing.assert_allclose(z,ref,atol=1)
    np.testing.assert_array_equal(z[g],a[g])
    assert not z[d>=radius].any()
    assert np.all(z<=a)
    np.testing.assert_array_equal(constrain_alpha(a,np.ones_like(g)),a)
    assert not constrain_alpha(a,np.zeros_like(g)).any()
    with pytest.raises(ValueError):constrain_alpha(a,g[:-1])
    with pytest.raises(ValueError):constrain_alpha(a,g,-1)


@pytest.mark.skipif(not shutil.which("ffmpeg"),reason="ffmpeg required")
def test_subject_video_mask_alignment_and_missing_guide(tmp_path):
    from ben3_mlx.video import segment_video
    w,h=32,24
    source=tmp_path/"source.mov"
    out=tmp_path/"out.mkv"
    rgb=np.full((3,h,w,3),100,np.uint8)
    subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r","24","-i","pipe:0","-c:v","qtrle",str(source)],input=rgb.tobytes(),check=True)
    class FakeModel:
        def iter_inference(self,frames,batch_size):
            for im in frames:
                a=im.convert("RGBA")
                a.putalpha(Image.new("L",im.size,180))
                yield a
    guides=tmp_path/"guides";guides.mkdir()
    expected=[]
    for i in range(3):
        g=np.zeros((h,w),np.uint8);g[:,i*8:i*8+8]=255
        Image.fromarray(g).save(guides/f"{i:06d}.png")
        expected.append(np.where(g,180,0).astype(np.uint8))
    assert segment_video(FakeModel(),source,out,subject_masks=guides,subject_margin=0)==3
    raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(out),"-vf","alphaextract","-pix_fmt","gray","-f","rawvideo","pipe:1"])
    np.testing.assert_array_equal(np.frombuffer(raw,np.uint8).reshape(3,h,w),expected)
    import hashlib,json
    manifest=guides/"manifest.json"
    manifest.write_text(json.dumps({"source_sha256":"0"*64,"frames":3}))
    with pytest.raises(ValueError,match="does not match"):
        segment_video(FakeModel(),source,tmp_path/"wrong-source.mkv",subject_masks=guides)
    manifest.write_text(json.dumps({"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"frames":4}))
    with pytest.raises(ValueError,match="frame count mismatch"):
        segment_video(FakeModel(),source,tmp_path/"wrong-count.mkv",subject_masks=guides)
    manifest.unlink()
    (guides/"000001.png").unlink()
    with pytest.raises(FileNotFoundError):
        segment_video(FakeModel(),source,tmp_path/"failed.mkv",subject_masks=guides)
    assert not (tmp_path/"failed.mkv").exists()
    assert not list(tmp_path.glob(".ben3-*"))
