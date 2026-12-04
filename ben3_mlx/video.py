"""Bounded-memory video inference with lossless RGBA video output."""
import argparse
import math
import os
from pathlib import Path
from fractions import Fraction
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .temporal import TemporalAlpha
from .keyframe import iter_keyframes
from .decontaminate import decontaminate_rgb
from PIL import Image
from . import BEN3


def _write_frames(stream,sink,size,smoother,decontaminate,overlap=False):
    """One outstanding CPU task at most; inference stays on the caller thread."""
    w,h=size
    def write(rgba):
        if rgba.mode!="RGBA" or rgba.size!=(w,h):
            raise ValueError("Inference returned an invalid RGBA frame")
        if smoother:
            rgb=np.asarray(rgba.convert("RGB"))
            alpha=np.asarray(rgba.getchannel("A"),dtype=np.float32)/255
            alpha=smoother.update(rgb,alpha)
            rgba.putalpha(Image.fromarray(np.rint(alpha*255).astype(np.uint8)))
        if decontaminate:
            alpha=np.asarray(rgba.getchannel("A"))
            rgb=decontaminate_rgb(np.asarray(rgba.convert("RGB")),alpha)
            rgba=Image.fromarray(rgb).convert("RGBA")
            rgba.putalpha(Image.fromarray(alpha))
        sink.write(rgba.tobytes())
    count=0
    if not overlap:
        for rgba in stream:
            write(rgba)
            count+=1
        return count
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix="ben3-output") as pool:
        pending=None
        for rgba in stream:
            if pending is not None:
                pending.result()
                count+=1
            pending=pool.submit(write,rgba)
        if pending is not None:
            pending.result()
            count+=1
    return count


def segment_video(model,source,output,*,batch_size=1,limit=None,temporal=False,keyframe_reuse=False,decontaminate=False):
    """Process a constant-rate video; write a silent, lossless RGBA MOV or MKV.

    Frame timestamps are represented by the nominal source frame rate.
    Variable-rate timing and audio are not copied. Refuse existing output.
    Optional temporal blending retains one previous alpha frame.
    """
    source,output=Path(source),Path(output)
    codecs={".mov":["-c:v","qtrle","-pix_fmt","argb"],
            ".mkv":["-c:v","ffv1","-level","3","-pix_fmt","bgra","-threads","4"]}
    suffix=output.suffix.lower()
    if suffix not in codecs:
        raise ValueError("Output must be .mov (QuickTime Animation) or .mkv (FFV1)")
    if output.exists() or output.resolve()==source.resolve():
        raise FileExistsError(output)
    if batch_size<1 or (limit is not None and limit<1):
        raise ValueError("batch_size and limit must be positive")
    if keyframe_reuse and batch_size!=1:
        raise ValueError("keyframe reuse requires batch_size=1")
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for video output")
    cap=cv2.VideoCapture(str(source))
    tmp=None
    proc=None
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open input: {source}")
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0:
            raise ValueError("Input video has no valid frame rate")
        ok,first=cap.read()
        if not ok:
            raise OSError("Input contains no decodable frames")
        h,w=first.shape[:2]
        def frames():
            yield Image.fromarray(cv2.cvtColor(first,cv2.COLOR_BGR2RGB))
            count=1
            while limit is None or count<limit:
                ok,frame=cap.read()
                if not ok:
                    break
                if frame.shape[:2]!=(h,w):
                    raise ValueError("Changing frame dimensions are unsupported")
                yield Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                count+=1
        output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".ben3-",suffix=suffix,dir=output.parent,delete=False) as f:
            tmp=Path(f.name)
        proc=subprocess.Popen([ffmpeg,"-nostdin","-hide_banner","-loglevel","error","-y",
            "-f","rawvideo","-pixel_format","rgba","-video_size",f"{w}x{h}",
            "-framerate",str(Fraction(fps).limit_denominator(1001)),"-i","pipe:0","-an",*codecs[suffix],str(tmp)],
            stdin=subprocess.PIPE)
        smoother=TemporalAlpha() if temporal else None
        # RGB restoration must use the final alpha and original source RGB.
        # A model configured for image RGB restoration must not restore twice.
        model_restore=getattr(model,"decontaminate",False)
        if keyframe_reuse:
            stream=iter_keyframes(model,frames())
        elif model_restore:
            def raw_stream():
                for im,mask in model.iter_masks(frames(),batch_size):
                    rgba=im.convert("RGBA")
                    rgba.putalpha(Image.fromarray(mask))
                    yield rgba
            stream=raw_stream()
        else:
            stream=model.iter_inference(frames(),batch_size)
        decontaminate=decontaminate or model_restore
        # Color correction can dominate 4K output. Overlap the CPU-only
        # postprocessing/pipe write with the next GPU inference, bounded to
        # one outstanding frame. Temporal state remains on the writer thread.
        count=_write_frames(stream,proc.stdin,(w,h),smoother,decontaminate,
                            overlap=decontaminate and w*h>=4_000_000)
        proc.stdin.close()
        if proc.wait()!=0 or count==0:
            raise RuntimeError("Video encoding failed")
        # Atomic publication without overwriting another writer's output.
        os.link(tmp,output)
        return count
    finally:
        cap.release()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc is not None and proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("-o","--output",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--precision",choices=("fp16","fp32"),default="fp16")
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--aspect",action="store_true",help="optional rectangular model grid (short side at least 75%%); may reduce accuracy")
    p.add_argument("--low-memory",action="store_true")
    p.add_argument("--decontaminate",action="store_true",help="optional foreground RGB halo correction after final alpha")
    p.add_argument("--refine-edges",action="store_true")
    p.add_argument("--hypothesis-ensemble",action="store_true",help="optional agreement-gated averaging of the three native masks")
    p.add_argument("--flip-ensemble",action="store_true")
    p.add_argument("--keyframe-reuse",action="store_true",help="approximate low-motion video acceleration; may change masks")
    p.add_argument("--temporal",action="store_true",help="optional motion-compensated alpha stabilization")
    a=p.parse_args()
    if a.batch_size<1:p.error("batch-size must be positive")
    if a.keyframe_reuse and a.batch_size!=1:p.error("keyframe reuse requires batch-size 1")
    model=BEN3(a.weights,a.size,a.precision,low_memory=a.low_memory,
               refine_edges=a.refine_edges,flip_ensemble=a.flip_ensemble,aspect=a.aspect,hypothesis_ensemble=a.hypothesis_ensemble)
    count=segment_video(model,a.input,a.output,batch_size=a.batch_size,temporal=a.temporal,keyframe_reuse=a.keyframe_reuse,decontaminate=a.decontaminate)
    print(f"{count} frames -> {a.output}")


if __name__=="__main__":
    main()
