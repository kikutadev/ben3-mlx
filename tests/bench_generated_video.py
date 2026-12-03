import argparse,cv2,numpy as np,json,time,statistics
from PIL import Image
from pathlib import Path
import mlx.core as mx
from ben3_mlx import BEN3
from ben3_mlx.refine import refine_alpha
from ben3_mlx.keyframe import KeyframeAlpha
from ben3_mlx.temporal import TemporalAlpha
parser=argparse.ArgumentParser(description="Sampled video mask comparison; no ground-truth alpha.")
parser.add_argument("video",type=Path)
parser.add_argument("--frames",type=int,default=72)
parser.add_argument("--start",type=int,default=0)
parser.add_argument("--stride",type=int,default=3)
parser.add_argument("--report",type=Path,required=True)
args=parser.parse_args()
if args.frames<1 or args.stride<1 or args.start<0:parser.error("positive frames and stride required")
path=str(args.video)
m=BEN3(precision='fp16',low_memory=True)
cap=cv2.VideoCapture(path)
if args.start:
 cap.set(cv2.CAP_PROP_POS_FRAMES,args.start)
state=KeyframeAlpha();smooth=TemporalAlpha()
rows=[]
for i in range(args.frames):
 ok,bgr=cap.read()
 if not ok:break
 if i%args.stride!=0:continue
 rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
 im=Image.fromarray(rgb)
 t=time.perf_counter();a=m.predict_masks([im])[0];dt=time.perf_counter()-t
 af=a.astype(np.float32)/255
 t=time.perf_counter();r=refine_alpha(rgb,af);refine=time.perf_counter()-t
 # Evaluate gating independently on sampled consecutive inputs.
 old=state.full_frames
 t=time.perf_counter();k=state.update(rgb,lambda:a);gate=time.perf_counter()-t
 r0=np.abs(k.astype(np.float32)/255-af)
 union=((a>127)|(k>127)).sum()
 t=time.perf_counter();s=smooth.update(rgb,r);st=time.perf_counter()-t
 row=dict(frame=i+args.start,infer_s=dt,refine_s=refine,gate_s=gate,smooth_s=st,peak=mx.get_peak_memory(),reused=state.full_frames==old,mae=float(r0.mean()),iou=float(((a>127)&(k>127)).sum()/union) if union else 1.0,refine_delta=float(np.abs(r-af).mean()),smooth_delta=float(np.abs(s-r).mean()))
 rows.append(row)
 print(i,row['reused'],round(dt,3),flush=True)
 mx.clear_cache()
cap.release()
if not rows:raise ValueError("No decodable frames")
args.report.write_text(json.dumps(rows,indent=2)+"\n")
print('frames',len(rows),'reuse',sum(r['reused'] for r in rows),'min IoU',min(r['iou'] for r in rows),'median inference',statistics.median(r['infer_s'] for r in rows),'refine',statistics.median(r['refine_s'] for r in rows),'temporal',statistics.median(r['smooth_s'] for r in rows),'peak',max(r['peak'] for r in rows))
del m,state,smooth
mx.clear_cache()
