"""Known-alpha stress cases for the subject constraint (not model accuracy)."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from ben3_mlx import constrain_alpha

def run():
    y,x=np.mgrid[:384,:512].astype(np.float32)
    # Soft elliptical subject and thin, slanted strands.
    d=np.sqrt(((x-248)/145)**2+((y-194)/99)**2)
    body=np.clip((1-d)*30+.5,0,1)
    hairs=np.zeros_like(body)
    for j in range(8):
        line=147+j*12+(.13+j*.014)*(x-120)
        hairs=np.maximum(hairs,np.clip(1.4-np.abs(y-line),0,1)*.6*((x>50)&(x<145)))
    target=np.maximum(body,hairs)
    rows=[]
    for width in (12,36,80):
        occ=(np.abs(x-255)<width/2)&(y>10)
        truth=target*(~occ)
        # Simulated original matte includes the foreground occluder.
        pred=np.maximum(truth,occ*.98)
        truth=np.rint(truth*255).astype(np.uint8)
        pred=np.rint(pred*255).astype(np.uint8)
        base=truth>=128
        k=np.ones((7,7),np.uint8)
        for mode,guide in (("accurate",base),("eroded",cv2.erode(base.astype(np.uint8),k)>0),
                           ("shifted",np.roll(base,6,axis=1)),("missed_region",base&(x<310))):
            z=constrain_alpha(pred,guide,8)
            err=lambda a:float(np.abs(a.astype(np.float32)-truth).mean()/255)
            soft=(truth>2)&(truth<253)
            rows.append(dict(occluder_width=width,guide=mode,base_mae=err(pred),
                guided_mae=err(z),soft_mae=float(np.abs(z.astype(np.float32)-truth)[soft].mean()/255),
                guide_inside_exact=bool(np.array_equal(z[guide],pred[guide])),
                lost_target_fraction=float(np.maximum(truth.astype(np.float32)-z,0).sum()/truth.sum())))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    rows=run()
    a.report.write_text(json.dumps(rows,indent=2)+"\n")
    for mode in ("accurate","eroded","shifted","missed_region"):
        r=[x for x in rows if x["guide"]==mode]
        print(mode,"MAE",np.mean([x["base_mae"] for x in r]),"->",np.mean([x["guided_mae"] for x in r]),"lost alpha",np.mean([x["lost_target_fraction"] for x in r]))
