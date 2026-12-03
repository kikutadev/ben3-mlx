"""Evaluate external guide suppression and decoded alpha parity on a video.

No true alpha is implied by the external guide; guide agreement is not accuracy.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
from PIL import Image,ImageDraw
from ben3_mlx import BEN3,constrain_alpha
from ben3_mlx.video import segment_video


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("guides",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--contact",type=Path)
    a=p.parse_args()
    model=BEN3(precision="fp16",low_memory=True,hypothesis_ensemble=True,refine_edges=True)
    rows=[]
    hashes=[]
    panels=[]
    class Measure:
        def iter_inference(self,frames,batch_size):
            for i,(im,alpha) in enumerate(model.iter_masks(frames,batch_size)):
                with Image.open(a.guides/f"{i:06d}.png") as g:
                    guide=np.asarray(g.convert("L"))>=128
                t=time.perf_counter()
                z=constrain_alpha(alpha,guide)
                elapsed=time.perf_counter()-t
                assert np.array_equal(alpha[guide],z[guide])
                outside=alpha[~guide].astype(np.float32)
                removed=outside-z[~guide].astype(np.float32)
                rows.append(dict(frame=i,base_area=float((alpha>=128).mean()),
                    guided_area=float((z>=128).mean()),guide_area=float(guide.mean()),
                    outside_removed_fraction=float(removed.sum()/max(1,outside.sum())),
                    inside_max_error=0,mean_alpha_change=float(np.abs(alpha.astype(np.float32)-z).mean()/255),
                    guide_seconds=elapsed,mlx_peak=mx.get_peak_memory(),mlx_active=mx.get_active_memory()))
                hashes.append(hashlib.sha256(z.tobytes()).hexdigest())
                if a.contact and i%12==0:
                    cells=[im.copy()]
                    for mask in (alpha,z):
                        rgba=im.convert("RGBA");rgba.putalpha(Image.fromarray(mask))
                        bg=Image.new("RGBA",im.size,(35,49,69,255));bg.alpha_composite(rgba)
                        cells.append(bg.convert("RGB"))
                    for cell in cells:cell.thumbnail((320,180))
                    panels.append((i,cells))
                rgba=im.convert("RGBA");rgba.putalpha(Image.fromarray(alpha))
                yield rgba
                if (i+1)%12==0:mx.clear_cache()
    t=time.perf_counter()
    n=segment_video(Measure(),a.video,a.output,subject_masks=a.guides)
    seconds=time.perf_counter()-t
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height,r_frame_rate,pix_fmt","-of","json",str(a.output)]))["streams"][0]
    size=meta["width"]*meta["height"]
    proc=subprocess.Popen(["ffmpeg","-v","error","-i",str(a.output),"-vf","alphaextract","-pix_fmt","gray","-f","rawvideo","pipe:1"],stdout=subprocess.PIPE)
    exact=0
    try:
        for expected in hashes:
            data=proc.stdout.read(size)
            assert len(data)==size
            assert hashlib.sha256(data).hexdigest()==expected
            exact+=1
        assert not proc.stdout.read(1)
        assert proc.wait()==0 and exact==n
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        proc.stdout.close()
    summary=dict(frames=n,seconds=seconds,alpha_exact_frames=exact,meta=meta,
                 mean_outside_removed=statistics.mean(r["outside_removed_fraction"] for r in rows),
                 median_guide_ms=statistics.median(r["guide_seconds"] for r in rows)*1000,
                 peak=max(r["mlx_peak"] for r in rows),first_active=rows[0]["mlx_active"],last_active=rows[-1]["mlx_active"])
    print(summary,flush=True)
    a.report.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n")
    if panels:
        sheet=Image.new("RGB",(960,202*len(panels)),(20,20,20));d=ImageDraw.Draw(sheet)
        for i,(frame,cells) in enumerate(panels):
            for j,c in enumerate(cells):
                sheet.paste(c,(j*320,i*202+22))
                d.text((j*320+4,i*202+4),(f"Source {frame}","BEN3","Guided BEN3")[j],fill="white")
        sheet.save(a.contact,quality=92)
    del model
    mx.clear_cache()

if __name__=="__main__":main()
