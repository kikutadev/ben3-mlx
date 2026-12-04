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


@pytest.mark.parametrize("module",["ben3_mlx.cli","ben3_mlx.video"])
def test_cli_help(module):
    import sys
    result=subprocess.run([sys.executable,"-m",module,"--help"],
                          check=True,capture_output=True,text=True)
    assert "75%" in result.stdout
    assert "--aspect" in result.stdout
    assert "--subject-masks" not in result.stdout


def test_overlapped_writer_order_and_failure():
    import io
    import threading
    from ben3_mlx.video import _write_frames
    frames=[Image.new("RGBA",(32,24),(i,90,40,120)) for i in range(8)]
    serial=io.BytesIO()
    overlap=io.BytesIO()
    assert _write_frames(iter(frames),serial,(32,24),None,True,False)==8
    assert _write_frames(iter(frames),overlap,(32,24),None,True,True)==8
    assert serial.getvalue()==overlap.getvalue()
    class Broken:
        def write(self,data):
            raise BrokenPipeError("test encoder failure")
    with pytest.raises(BrokenPipeError):
        _write_frames(iter(frames),Broken(),(32,24),None,True,True)
    with pytest.raises(ValueError):
        _write_frames(iter([frames[0],Image.new("RGB",(32,24))]),io.BytesIO(),
                      (32,24),None,False,True)
    assert not any(t.name.startswith("ben3-output") for t in threading.enumerate())


def test_overlapped_writer_bounded():
    import threading
    from ben3_mlx.video import _write_frames
    release=threading.Event()
    entered=threading.Event()
    seen=[]
    frame=Image.new("RGBA",(16,16))
    def frames():
        for i in range(5):
            seen.append(i)
            if i==1:
                assert entered.wait(2)
                release.set()
            yield frame.copy()
    class Sink:
        def write(self,data):
            entered.set()
            assert release.wait(2)
    assert _write_frames(frames(),Sink(),frame.size,None,False,True)==5
    assert seen==list(range(5))
