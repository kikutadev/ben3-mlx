"""Image background removal command-line interface."""
import argparse
from pathlib import Path
from PIL import Image
from . import BEN3

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs="+",type=Path)
    p.add_argument("-o","--output-dir",type=Path,required=True)
    source=p.add_mutually_exclusive_group()
    source.add_argument("--weights",type=Path)
    source.add_argument("--repo-id",help="native Hugging Face model repository")
    p.add_argument("--revision",help="Hugging Face commit or tag")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--precision",choices=("fp32","fp16"),default="fp32")
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--decontaminate",action="store_true",help="optional foreground RGB halo correction")
    p.add_argument("--refine-edges",action="store_true",help="refine alpha boundaries at original image resolution")
    p.add_argument("--hypothesis-ensemble",action="store_true",help="optional agreement-gated averaging of the three native masks")
    p.add_argument("--flip-ensemble",action="store_true",help="average original and horizontally reflected predictions (two forwards)")
    p.add_argument("--aspect",action="store_true",help="optional rectangular model grid (short side at least 75%%); may reduce accuracy")
    p.add_argument("--low-memory",action="store_true",help="reduce decoder activation memory; small floating-point differences are possible")
    p.add_argument("--mask",action="store_true",help="also save grayscale alpha masks")
    a=p.parse_args()
    if a.batch_size<1: p.error("batch-size must be positive")
    destinations=[a.output_dir/(f.stem+".png") for f in a.inputs]
    if len(set(destinations))!=len(destinations): p.error("duplicate output filenames")
    if any(out.resolve()==src.resolve() for out in destinations for src in a.inputs):
        p.error("output would overwrite an input")
    masks=[f.with_name(f.stem+".mask.png") for f in destinations] if a.mask else []
    outputs=destinations+masks
    if len(set(outputs))!=len(outputs) or any(f.exists() for f in outputs):
        p.error("output already exists or filenames collide")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    model=BEN3.from_pretrained(a.repo_id,revision=a.revision,image_size=a.size,precision=a.precision,low_memory=a.low_memory,flip_ensemble=a.flip_ensemble,refine_edges=a.refine_edges,aspect=a.aspect,decontaminate=a.decontaminate,hypothesis_ensemble=a.hypothesis_ensemble) if a.repo_id else BEN3(a.weights,a.size,a.precision,low_memory=a.low_memory,flip_ensemble=a.flip_ensemble,refine_edges=a.refine_edges,aspect=a.aspect,decontaminate=a.decontaminate,hypothesis_ensemble=a.hypothesis_ensemble)
    for start in range(0,len(a.inputs),a.batch_size):
        batch=[]
        for path in a.inputs[start:start+a.batch_size]:
            with Image.open(path) as im: batch.append(im.copy())
        for j,img in enumerate(model.inference(batch,a.batch_size),start):
            img.save(destinations[j])
            if a.mask: img.getchannel("A").save(masks[j])
            print(destinations[j])
if __name__=="__main__": main()
