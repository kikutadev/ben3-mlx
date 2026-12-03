"""Opt-in approximate mask reuse for low-motion video."""
import cv2
import numpy as np
from PIL import Image


class KeyframeAlpha:
    """Reuse only from a full inference keyframe, never from a propagated mask.

    Strict RGB and forward/backward-flow gates are heuristics, not a
    guarantee of semantic equivalence. A full inference occurs after at
    most three approximate frames. Exact RGB repeats can reuse indefinitely.
    """
    def __init__(self):
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.rgb=None
        self.small=None
        self.alpha=None
        self.age=0
        self.full_frames=0
        self.reused_frames=0
        self.exact_frames=0

    @staticmethod
    def thumbnail(rgb):
        h,w=rgb.shape[:2]
        scale=min(1,512/max(h,w))
        return cv2.resize(rgb,(max(16,round(w*scale)),max(16,round(h*scale))),
                          interpolation=cv2.INTER_AREA)

    def remember(self,rgb,small,alpha):
        self.rgb=rgb.copy()
        self.small=small
        self.alpha=alpha.copy()
        self.age=0
        self.full_frames+=1

    def propagate(self,cur):
        old=self.small
        a=cv2.cvtColor(cur,cv2.COLOR_RGB2GRAY)
        b=cv2.cvtColor(old,cv2.COLOR_RGB2GRAY)
        if np.abs(cur.astype(np.float32)-old).mean()>12:
            return None
        flow=self.flow.calc(a,b,None)
        back=self.flow.calc(b,a,None)
        y,x=np.mgrid[:a.shape[0],:a.shape[1]].astype(np.float32)
        X,Y=x+flow[:,:,0],y+flow[:,:,1]
        prev=cv2.remap(old,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        inv=cv2.remap(back,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        diff=np.abs(cur.astype(np.float32)-prev).mean(axis=-1)
        fb=np.linalg.norm(flow+inv,axis=-1)
        mask=cv2.resize(self.alpha.astype(np.float32)/255,(a.shape[1],a.shape[0]),
                        interpolation=cv2.INTER_AREA)
        warped=cv2.remap(mask,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        # Small foregrounds can vanish even when global RGB error is low.
        area=float(np.mean(warped>.5))
        if not .02<=area<=.98:
            return None
        edge=((warped>.02)&(warped<.98))
        edge |= cv2.morphologyEx((warped>.5).astype(np.uint8),cv2.MORPH_GRADIENT,
                                 np.ones((3,3),np.uint8))>0
        edge=cv2.dilate(edge.astype(np.uint8),None,iterations=3)>0
        if not edge.any():
            return None
        valid=(X>=0)&(X<=a.shape[1]-1)&(Y>=0)&(Y<=a.shape[0]-1)
        bad=(diff>12)|(fb>1.5)|~valid
        # A small new object or occluder can be invisible to a global mean.
        local=cv2.boxFilter(diff,-1,(16,16),normalize=True,borderType=cv2.BORDER_REFLECT)
        if (local.max()>12 or diff.mean()>2 or bad.mean()>.025 or bad[edge].mean()>.025
                or diff[edge].mean()>3):
            return None
        h,w=self.alpha.shape
        f=cv2.resize(flow,(w,h),interpolation=cv2.INTER_LINEAR)
        f[:,:,0]*=w/a.shape[1]
        f[:,:,1]*=h/a.shape[0]
        out=np.empty_like(self.alpha)
        xx=np.arange(w,dtype=np.float32)[None,:]
        for start in range(0,h,256):
            end=min(h,start+256)
            yy=np.arange(start,end,dtype=np.float32)[:,None]
            out[start:end]=cv2.remap(self.alpha,xx+f[start:end,:,0],
                                      yy+f[start:end,:,1],cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
        return out

    def update(self,rgb,infer):
        """Return uint8 mask; infer() is called only when reuse is rejected."""
        h,w=rgb.shape[:2]
        same_shape=self.rgb is not None and self.rgb.shape==rgb.shape
        if same_shape and np.array_equal(self.rgb,rgb):
            self.exact_frames+=1
            return self.alpha.copy()
        small=self.thumbnail(rgb)
        if same_shape and min(h,w)>=16 and self.age<3:
            out=self.propagate(small)
            if out is not None:
                self.age+=1
                self.reused_frames+=1
                return out
        alpha=infer()
        self.remember(rgb,small,alpha)
        return alpha


def iter_keyframes(model,frames):
    """Yield RGBA frames using a clip-local bounded history."""
    state=KeyframeAlpha()
    for im in frames:
        rgb=np.asarray(im.convert("RGB"))
        alpha=state.update(rgb,lambda:model.predict_masks([im])[0])
        rgba=im.convert("RGBA")
        rgba.putalpha(Image.fromarray(alpha))
        yield rgba
