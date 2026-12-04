"""Compare serial and overlapped CPU video output on resampled Muse footage."""
import argparse, json, resource, statistics, subprocess, tempfile, time
from pathlib import Path
import mlx.core as mx
from ben3_mlx import BEN3
import ben3_mlx.video as video

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--frames",type=int,default=12)
    p.add_argument("--repeat",type=int,default=2)
    p.add_argument("--mode",choices=["both","serial","overlap"],default="both")
    p.add_argument("--temporal",action="store_true")
    p.add_argument("--codec",choices=["mkv","mov"],default="mkv")
    a=p.parse_args()
    m=BEN3("weights/ben3.safetensors",precision="fp16",refine_edges=True)
    original=video._write_frames
    rows=[]
    with tempfile.TemporaryDirectory(dir="research",prefix="overlap-") as directory:
        d=Path(directory)
        src=d/"source.mkv"
        subprocess.run(["ffmpeg","-v","error","-ss","3","-i",a.source,"-frames:v",str(a.frames),"-vf","scale=3840:2160","-an","-c:v","ffv1","-threads","4",str(src)],check=True)
        try:
            # Warm up both the model and source-resolution path.
            if a.mode!="both":
                def warm_writer(stream,sink,size,smoother,decontaminate,overlap=False):
                    return original(stream,sink,size,smoother,decontaminate,overlap=a.mode=="overlap")
                video._write_frames=warm_writer
            warm=d/"warm.mkv"
            video.segment_video(m,src,warm,limit=2,decontaminate=True,temporal=a.temporal)
            warm.unlink()
            for i in range(a.repeat):
                modes=["serial","overlap"] if a.mode=="both" else [a.mode]
                if i%2:modes.reverse()
                for mode in modes:
                    def writer(stream,sink,size,smoother,decontaminate,overlap=False):
                        return original(stream,sink,size,smoother,decontaminate,overlap=mode=="overlap")
                    video._write_frames=writer
                    out=d/("output."+a.codec)
                    mx.synchronize();mx.reset_peak_memory()
                    t=time.perf_counter()
                    n=video.segment_video(m,src,out,decontaminate=True,temporal=a.temporal)
                    elapsed=time.perf_counter()-t
                    raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(out),"-pix_fmt","rgba","-f","framemd5","-"])
                    hashes=[x.split(",")[-1].strip() for x in raw.decode().splitlines() if x and not x.startswith("#")]
                    assert n==a.frames and len(hashes)==n
                    rows.append(dict(mode=mode,frames=n,seconds=elapsed,fps=n/elapsed,rgba_md5=hashes,
                                     peak_bytes=mx.get_peak_memory(),output_bytes=out.stat().st_size))
                    out.unlink()
        finally:video._write_frames=original
    exact=all(x["rgba_md5"]==rows[0]["rgba_md5"] for x in rows)
    print(json.dumps(dict(source=a.source,size=[3840,2160],temporal=a.temporal,codec=a.codec,exact=exact,rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=rows,
        median_s={k:statistics.median(x["seconds"] for x in rows if x["mode"]==k) for k in sorted({x["mode"] for x in rows})}),indent=2))
if __name__=="__main__":main()
