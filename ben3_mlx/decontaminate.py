"""Conservative optional foreground RGB decontamination."""
import cv2
import numpy as np


def decontaminate_rgb(rgb, alpha):
    """Estimate foreground color near soft-alpha boundaries.

    Assumes source RGB is a composite over an unknown background. Local
    confident background samples estimate its color. A regularized inverse
    composite avoids unstable division by small alpha. No alpha is changed.
    Areas with no nearby confident background are left unchanged.
    """
    h,w=alpha.shape
    if rgb.shape!=(h,w,3) or rgb.dtype!=np.uint8 or alpha.dtype!=np.uint8:
        raise ValueError("expected uint8 RGB HWC and alpha HW")
    r=min(64,max(4,round(max(h,w)/64)))
    out=np.empty_like(rgb)
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-r)
        hi=min(h,end+r)
        a=alpha[lo:hi].astype(np.float32)/255
        c=rgb[lo:hi].astype(np.float32)/255
        # Only near-transparent samples can act as background evidence.
        weight=np.clip((.08-a)/.08,0,1)
        def box(x):return cv2.boxFilter(x,-1,(2*r+1,2*r+1),normalize=True,borderType=cv2.BORDER_REFLECT)
        den=box(weight)
        bg=box(c*weight[:,:,None])/np.maximum(den[:,:,None],1e-6)
        second=box(c*c*weight[:,:,None])/np.maximum(den[:,:,None],1e-6)
        sigma=np.sqrt(np.maximum(second-bg*bg,0).mean(axis=-1))
        # A locally textured/multicolored background is ambiguous.
        confidence=np.clip((.12-sigma)/.06,0,1)
        aa=a[:,:,None]
        reg=.08
        estimate=(aa*(c-(1-aa)*bg)+reg*c)/(aa*aa+reg)
        strength=np.clip(den/.15,0,1)*np.clip((1-a)*4,0,1)
        strength*=np.clip(a/.05,0,1)*confidence
        q=c+strength[:,:,None]*np.clip(estimate-c,-.35,.35)
        s=slice(start-lo,end-lo)
        out[start:end]=np.rint(np.clip(q[s],0,1)*255).astype(np.uint8)
    return out
