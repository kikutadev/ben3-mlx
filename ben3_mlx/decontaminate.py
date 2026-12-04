"""Conservative optional foreground RGB decontamination."""
import cv2
import numpy as np

def decontaminate_rgb(rgb,alpha):
    """Correct soft-alpha foreground color using nearby background samples.

    Skip opaque/transparent-only tiles. Preserve the original one-radius
    neighborhood and use the full stripe for dense masks. Alpha is unchanged.
    """
    tile=512
    h,w=alpha.shape
    if rgb.shape!=(h,w,3) or rgb.dtype!=np.uint8 or alpha.dtype!=np.uint8:
        raise ValueError("expected uint8 RGB HWC and alpha HW")
    r=min(64,max(4,round(max(h,w)/64)))
    out=rgb.copy()
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-r)
        hi=min(h,end+r)
        core=alpha[start:end]
        active=(core>0)&(core<255)
        cols=np.flatnonzero(active.any(axis=0))
        if not cols.size:
            continue
        ranges=[(left,min(w,left+tile))
                for left in range((int(cols[0])//tile)*tile,int(cols[-1])+1,tile)
                if active[:,left:min(w,left+tile)].any()]
        if h*w<4_000_000 or sum(right-left for left,right in ranges)>=.75*w:
            ranges=[(0,w)]
        for left,right in ranges:
            l=max(0,left-r)
            u=min(w,right+r)
            a=alpha[lo:hi,l:u].astype(np.float32)/255
            c=rgb[lo:hi,l:u].astype(np.float32)/255
            weight=np.clip((.08-a)/.08,0,1)
            def box(x):return cv2.boxFilter(x,-1,(2*r+1,2*r+1),normalize=True,borderType=cv2.BORDER_REFLECT)
            den=box(weight)
            bg=box(c*weight[:,:,None])/np.maximum(den[:,:,None],1e-6)
            second=box(c*c*weight[:,:,None])/np.maximum(den[:,:,None],1e-6)
            sigma=np.sqrt(np.maximum(second-bg*bg,0).mean(axis=-1))
            confidence=np.clip((.12-sigma)/.06,0,1)
            aa=a[:,:,None]
            reg=.08
            estimate=(aa*(c-(1-aa)*bg)+reg*c)/(aa*aa+reg)
            strength=np.clip(den/.15,0,1)*np.clip((1-a)*4,0,1)
            strength*=np.clip(a/.05,0,1)*confidence
            q=c+strength[:,:,None]*np.clip(estimate-c,-.35,.35)
            s=slice(start-lo,end-lo)
            out[start:end,left:right]=np.rint(np.clip(q[s,left-l:right-l],0,1)*255).astype(np.uint8)
    return out
