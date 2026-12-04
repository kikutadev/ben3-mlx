"""Optional edge-aware alpha refinement at source image resolution."""
import cv2
import numpy as np


def refine_alpha(rgb, alpha):
    """Return float32 alpha with local luminance-guided boundary refinement.

    Only pixels in the dilated uncertainty band may change. Skip empty
    tiles and retain a two-radius halo around active tiles, so both box
    filtering stages see the same neighborhood as the full-width path.
    Dense stripes use the original full-width calculation.
    """
    h,w=alpha.shape
    if rgb.shape != (h,w,3):
        raise ValueError("RGB and alpha shapes must agree")
    r=max(2,round(max(w,h)/512))
    window=(2*r+1,2*r+1)
    out=alpha.copy()
    def box(x):
        return cv2.boxFilter(x,-1,window,normalize=True,borderType=cv2.BORDER_REFLECT)
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-2*r)
        hi=min(h,end+2*r)
        p=alpha[lo:hi]
        uncertain=((p>.02)&(p<.98)).astype(np.uint8)
        band=cv2.dilate(uncertain,None,iterations=r).astype(bool)
        s=slice(start-lo,end-lo)
        cols=np.flatnonzero(band[s].any(axis=0))
        if not cols.size:
            continue
        tile=512
        ranges=[(left,min(w,left+tile))
                for left in range((int(cols[0])//tile)*tile,int(cols[-1])+1,tile)
                if band[s,left:min(w,left+tile)].any()]
        if h*w<4_000_000 or sum(right-left for left,right in ranges)>=.75*w:
            ranges=[(0,w)]
        for left,right in ranges:
            l=max(0,left-2*r)
            u=min(w,right+2*r)
            a0=p[:,l:u]
            guide=cv2.cvtColor(rgb[lo:hi,l:u],cv2.COLOR_RGB2GRAY).astype(np.float32)/255
            mi,mp=box(guide),box(a0)
            a=(box(guide*a0)-mi*mp)/(np.maximum(box(guide*guide)-mi*mi,0)+.001)
            b=mp-a*mi
            q=np.clip(box(a)*guide+box(b),0,1)
            np.copyto(out[start:end,left:right],q[s,left-l:right-l],
                      where=band[s,left:right])
    return out
