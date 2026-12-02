import argparse,cv2,numpy as np,json,time
from PIL import Image
from pathlib import Path
from ben3_mlx import BEN3
parser=argparse.ArgumentParser(description='Known-motion alpha consistency study; translated still images, not native video ground truth.')
parser.add_argument('manifest',type=Path)
parser.add_argument('--report',type=Path,required=True)
args=parser.parse_args()
rows=json.loads(args.manifest.read_text())
model=BEN3(precision='fp16')
def metrics(a,g):
 return float(np.abs(a-g).mean())
def warp(a,M,wh):return cv2.warpAffine(a,M,wh,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
from ben3_mlx.temporal import TemporalAlpha
report=[]
for row in rows:
 rgb=np.asarray(Image.open(row['image']).convert('RGB').resize((768,512)))
 gt=np.asarray(Image.open(row['mask']).convert('L').resize((768,512)),dtype=np.float32)/255
 h,w=gt.shape
 smoother=TemporalAlpha()
 last={}
 result={k:[] for k in ('base','ema','flow')};jitter={k:[] for k in result};times=[]
 for i in range(12):
  dx=2.2*i;dy=1.3*i+2*np.sin(i*.6)
  M=np.float32([[1,0,dx],[0,1,dy]])
  im=warp(rgb,M,(w,h));g=warp(gt,M,(w,h))
  a=model.predict_masks([Image.fromarray(im)])[0].astype(np.float32)/255
  if i:
   t=time.perf_counter();f=smoother.update(im,a);times.append(time.perf_counter()-t)
   e=.5*a+.5*last['ema']
  else:f=smoother.update(im,a);e=a
  for k,z in [('base',a),('ema',e),('flow',f)]:
   result[k].append(metrics(z,g))
   if i:
    delta=np.float32([[1,0,dx-prev_dx],[0,1,dy-prev_dy]])
    old=warp(last[k],delta,(w,h))
    # Compare after the known motion; exclude boundary effects.
    jitter[k].append(metrics(z[32:-32,32:-32],old[32:-32,32:-32]))
   last[k]=z
  prev_rgb=im;prev_dx=dx;prev_dy=dy
 r=dict(name=row['name'],category=row['category'],mae={k:float(np.mean(v)) for k,v in result.items()},motion_aligned_delta={k:float(np.mean(v)) for k,v in jitter.items()},flow_seconds=float(np.median(times)))
 print(json.dumps(r),flush=True);report.append(r)
args.report.write_text(json.dumps(report,indent=2))
