"""Bounded-memory video inference with lossless RGBA video output."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from fractions import Fraction
import shutil
import subprocess
import tempfile
import cv2
import numpy as np
from .temporal import TemporalAlpha
from .keyframe import iter_keyframes
from .decontaminate import decontaminate_rgb
from .subject import constrain_alpha
from PIL import Image
from . import BEN3


def segment_video(model,source,output,*,batch_size=1,limit=None,temporal=False,keyframe_reuse=False,decontaminate=False,subject_masks=None,subject_margin=None):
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
    expected_guides=None
    if subject_masks is not None:
        subject_masks=Path(subject_masks)
        if not subject_masks.is_dir():
            raise NotADirectoryError(subject_masks)
        manifest=subject_masks/"manifest.json"
        if manifest.is_file():
            info=json.loads(manifest.read_text())
            if "source_sha256" in info:
                with source.open("rb") as f:
                    sha=hashlib.sha256()
                    for chunk in iter(lambda:f.read(1024*1024),b""):
                        sha.update(chunk)
                    digest=sha.hexdigest()
                if digest!=info["source_sha256"]:
                    raise ValueError("Subject mask manifest does not match source video")
            expected_guides=info.get("frames")
            if expected_guides is not None and (not isinstance(expected_guides,int) or expected_guides<1):
                raise ValueError("Invalid subject mask frame count")
    if subject_margin is not None and (not isinstance(subject_margin,int) or subject_margin<0):
        raise ValueError("subject_margin must be a nonnegative integer")
    if subject_margin is not None and subject_masks is None:
        raise ValueError("subject_margin requires subject_masks")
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
        count=0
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
        for rgba in stream:
            if rgba.mode!="RGBA" or rgba.size!=(w,h):
                raise ValueError("Inference returned an invalid RGBA frame")
            if smoother:
                rgb=np.asarray(rgba.convert("RGB"))
                alpha=np.asarray(rgba.getchannel("A"),dtype=np.float32)/255
                alpha=smoother.update(rgb,alpha)
                rgba.putalpha(Image.fromarray(np.rint(alpha*255).astype(np.uint8)))
            if subject_masks is not None:
                # Frame-indexed masks are explicit. A missing or mismatched
                # guide must fail, never silently revert to all foreground.
                path=subject_masks/f"{count:06d}.png"
                with Image.open(path) as guide:
                    if guide.size!=(w,h):
                        raise ValueError(f"Subject mask size mismatch: {path.name}")
                    a=constrain_alpha(np.asarray(rgba.getchannel("A")),
                                      np.asarray(guide.convert("L")),subject_margin)
                rgba.putalpha(Image.fromarray(a))
            if decontaminate:
                alpha=np.asarray(rgba.getchannel("A"))
                rgb=decontaminate_rgb(np.asarray(rgba.convert("RGB")),alpha)
                rgba=Image.fromarray(rgb).convert("RGBA")
                rgba.putalpha(Image.fromarray(alpha))
            proc.stdin.write(rgba.tobytes())
            count+=1
        if expected_guides is not None and count!=(min(limit,expected_guides) if limit is not None else expected_guides):
            raise ValueError("Subject mask manifest frame count mismatch")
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
    p.add_argument("--aspect",action="store_true",help="optional rectangular model grid (short side at least 75%); may reduce accuracy")
    p.add_argument("--low-memory",action="store_true")
    p.add_argument("--decontaminate",action="store_true",help="optional foreground RGB halo correction after final alpha")
    p.add_argument("--refine-edges",action="store_true")
    p.add_argument("--hypothesis-ensemble",action="store_true",help="optional agreement-gated averaging of the three native masks")
    p.add_argument("--flip-ensemble",action="store_true")
    p.add_argument("--keyframe-reuse",action="store_true",help="approximate low-motion video acceleration; may change masks")
    p.add_argument("--subject-masks",type=Path,help="folder of source-resolution binary PNG guides numbered 000000.png, 000001.png, ...")
    p.add_argument("--subject-margin",type=int,help="soft outer guide margin in source pixels (default scales with image size)")
    p.add_argument("--temporal",action="store_true",help="optional motion-compensated alpha stabilization")
    a=p.parse_args()
    if a.batch_size<1:p.error("batch-size must be positive")
    if a.keyframe_reuse and a.batch_size!=1:p.error("keyframe reuse requires batch-size 1")
    model=BEN3(a.weights,a.size,a.precision,low_memory=a.low_memory,
               refine_edges=a.refine_edges,flip_ensemble=a.flip_ensemble,aspect=a.aspect,hypothesis_ensemble=a.hypothesis_ensemble)
    count=segment_video(model,a.input,a.output,batch_size=a.batch_size,temporal=a.temporal,keyframe_reuse=a.keyframe_reuse,decontaminate=a.decontaminate,subject_masks=a.subject_masks,subject_margin=a.subject_margin)
    print(f"{count} frames -> {a.output}")


if __name__=="__main__":
    main()
