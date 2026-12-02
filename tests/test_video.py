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
