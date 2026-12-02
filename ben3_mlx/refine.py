"""Optional edge-aware alpha refinement at source image resolution."""
import cv2
import numpy as np


def refine_alpha(rgb, alpha):
    """Return a float32 alpha with local luminance-guided boundary refinement.

    RGB is uint8 HWC; alpha is float32 HW in [0, 1].  A two-radius halo
    makes the stripe-local box filters equivalent to a full-image filter.
    The confident interior/exterior is left unchanged. This cannot recover
    a foreground object missed by the segmentation model.
    """
    h,w=alpha.shape
    if rgb.shape != (h,w,3):
        raise ValueError("RGB and alpha shapes must agree")
    r=max(2,round(max(w,h)/512))
    window=(2*r+1,2*r+1)
    out=np.empty((h,w),dtype=np.float32)
    # Bound the working set for high-resolution sources.
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-2*r)
        hi=min(h,end+2*r)
        p=alpha[lo:hi]
        guide=cv2.cvtColor(rgb[lo:hi],cv2.COLOR_RGB2GRAY).astype(np.float32)/255
        def box(x):
            return cv2.boxFilter(x,-1,window,normalize=True,borderType=cv2.BORDER_REFLECT)
        mi,mp=box(guide),box(p)
        a=(box(guide*p)-mi*mp)/(np.maximum(box(guide*guide)-mi*mi,0)+.001)
        b=mp-a*mi
        q=np.clip(box(a)*guide+box(b),0,1)
        uncertain=((p>.02)&(p<.98)).astype(np.uint8)
        band=cv2.dilate(uncertain,None,iterations=r).astype(bool)
        s=slice(start-lo,end-lo)
        out[start:end]=np.where(band[s],q[s],p[s])
    return out
