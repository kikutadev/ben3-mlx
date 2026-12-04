"""Generate the public gallery's actual BEN3 outputs from original generated media."""
import argparse, io, json, subprocess, time, statistics
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import mlx.core as mx
from ben3_mlx import BEN3

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stills",type=Path,default=ROOT/"research/gallery")
    a=p.parse_args()
    assets=ROOT/"docs/assets";assets.mkdir(parents=True,exist_ok=True)
    cases=[]
    for ident,title,description,clip,t in [
        ("garden","Moving fabric","Windblown hair, a moving skirt and a detailed garden.","generated-muse-20261203",3),
        ("cat","Fur & occlusion","Fine fur against furniture; the model may retain connected furniture.","generated-muse-cat-20261203",3),
        ("garden-motion","Complex silhouette","A different pose in the same garden sequence.","generated-muse-20261203",7),
        ("cat-motion","Overlapping foreground","A later frame of the cat sequence, with overlapping objects.","generated-muse-cat-20261203",7)]:
        path=ROOT/"research"/clip/"source.mp4"
        raw=subprocess.check_output(["ffmpeg","-v","error","-ss",str(t),"-i",str(path),"-frames:v","1","-f","image2pipe","-vcodec","png","-"])
        cases.append((ident,title,description,f"Muse video · {t}s frame",Image.open(io.BytesIO(raw)).convert("RGB")))
    stills=[("florist","Hair, glass & fabric","Fine hair, translucent fabric and glass against a busy shop. Transparent interiors can retain background."),
            ("bicycle","Fine structures","Thin spokes and overlapping foreground/background details."),
            ("illustration","Illustrated character","Fine drawn outlines and accessories against a detailed background.")]
    for ident,title,desc in stills:
        path=a.stills/(ident+".png")
        if path.exists():
            with Image.open(path) as im: cases.insert(0,(ident,title,desc,"AI-generated still · ChatGPT via ego",ImageOps.exif_transpose(im).convert("RGB")))
    cases.sort(key=lambda case: case[-1].height>case[-1].width)
    model=BEN3(precision="fp16",hypothesis_ensemble=True,refine_edges=True,decontaminate=True)
    model.inference(cases[0][-1])
    rows=[]
    for ident,title,description,source,im in cases:
        t=[]
        for _ in range(3):
            mx.synchronize();start=time.perf_counter()
            rgba=model.inference(im);mx.synchronize()
            t.append(time.perf_counter()-start)
        im.save(assets/(ident+"-before.webp"),lossless=True,method=4)
        rgba.save(assets/(ident+"-after.webp"),lossless=True,method=4,exact=True)
        alpha=np.asarray(rgba.getchannel("A"))
        assert rgba.size==im.size and alpha.min()<255 and alpha.max()>0
        with Image.open(assets/(ident+"-after.webp")) as check:
            np.testing.assert_array_equal(np.asarray(check.getchannel("A")),alpha)
        rows.append(dict(id=ident,title=title,description=description,source=source,width=im.width,height=im.height,ms=round(statistics.median(t)*1000),transparent=int(np.count_nonzero(alpha==0)),opaque=int(np.count_nonzero(alpha==255))))
        print(ident,im.size,rows[-1]["ms"],flush=True)
    (ROOT/"docs/cases.js").write_text("window.BEN3_CASES = "+json.dumps(rows,ensure_ascii=False,indent=2)+";\n")
    (ROOT/"docs/cases.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":main()
