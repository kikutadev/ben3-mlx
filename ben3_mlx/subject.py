"""Optional subject-mask constraint; independent of the mask generator."""
import cv2
import numpy as np


def constrain_alpha(alpha, guide, margin=None):
    """Suppress alpha outside a binary subject guide with a soft outer margin.

    Both arrays are source-resolution HW; alpha is uint8, guide is bool or
    uint8 (>=128 is foreground). An empty guide deliberately yields zero.
    Inside guide pixels are unchanged. This cannot recover missed foreground.
    The default margin scales from 8 pixels at a 1280-pixel long side.
    """
    alpha=np.asarray(alpha)
    guide=np.asarray(guide)
    if alpha.ndim!=2 or alpha.dtype!=np.uint8 or guide.shape!=alpha.shape:
        raise ValueError("expected matching HW uint8 alpha and subject mask")
    if guide.dtype not in (np.dtype(bool),np.dtype(np.uint8)):
        raise ValueError("subject guide must be bool or uint8")
    h,w=alpha.shape
    if not h or not w:
        raise ValueError("empty image")
    if margin is None:
        margin=max(2,round(max(h,w)/160))
    if not isinstance(margin,(int,np.integer)) or margin<0:
        raise ValueError("subject margin must be a nonnegative integer")
    inside=guide if guide.dtype==bool else guide>=128
    if not inside.any():
        return np.zeros_like(alpha)
    if inside.all():
        return alpha.copy()
    if margin==0:
        return np.where(inside,alpha,0).astype(np.uint8)
    # A halo of margin rows suffices because more distant guide pixels
    # have zero weight. Avoid a full-image float32 distance field at 4K.
    out=np.empty_like(alpha)
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-margin)
        hi=min(h,end+margin)
        mask=inside[lo:hi]
        if not mask.any():
            out[start:end]=0
            continue
        d=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        d=d[start-lo:end-lo]
        t=np.clip(1-d/margin,0,1)
        weight=t*t*(3-2*t)
        out[start:end]=np.rint(alpha[start:end]*weight).astype(np.uint8)
    return out
