import argparse,cv2,time,json,resource
from PIL import Image
import mlx.core as mx
import numpy as np
from ben3_mlx import BEN3
parser=argparse.ArgumentParser(description='Measure streaming video inference, excluding encoding.')
parser.add_argument('source')
parser.add_argument('--frames',type=int,default=16)
parser.add_argument('--batch-size',type=int,default=1)
parser.add_argument('--low-memory',action='store_true')
args=parser.parse_args()
src=args.source;batch=args.batch_size;low=args.low_memory
if batch<1 or args.frames<1:parser.error('positive frames and batch size required')
m=BEN3(precision='fp16',low_memory=low)
def frames(n):
 cap=cv2.VideoCapture(src)
 try:
  for i in range(n):
   ok,f=cap.read()
   if not ok:break
   yield Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 finally:cap.release()
for _ in m.iter_inference(frames(batch),batch):pass
mx.clear_cache();mx.reset_peak_memory()
t=time.perf_counter();peaks=[];sums=[]
for a in m.iter_inference(frames(args.frames),batch):
 sums.append(int(np.asarray(a.getchannel('A')).sum()))
 peaks.append(mx.get_peak_memory())
elapsed=time.perf_counter()-t
print(json.dumps(dict(batch=batch,low=low,frames=len(sums),seconds=elapsed,fps=len(sums)/elapsed,peak_bytes=max(peaks),rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,alpha_sums=sums)),flush=True)
