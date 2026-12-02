"""Optional motion-compensated alpha stabilization for sequential video."""
import cv2
import numpy as np


class TemporalAlpha:
    """One-frame history, with occlusion and photometric confidence gates.

    Input RGB is uint8 HWC and alpha is float32 HW in [0, 1].
    Create a new instance for every clip; reset() at explicit scene cuts.
    This is a heuristic, not a trained video matting network.
    """
    def __init__(self):
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.reset()

    def reset(self):
        self.gray=None
        self.alpha=None

    def update(self,rgb,alpha):
        h,w=alpha.shape
        if rgb.shape!=(h,w,3):
            raise ValueError("RGB and alpha shapes must agree")
        # DIS requires both dimensions to be at least 12.
        if min(h,w)<16:
            self.reset()
            return alpha
        scale=min(1,512/max(w,h))
        wh=(max(16,round(w*scale)),max(16,round(h*scale)))
        gray=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),wh,
                        interpolation=cv2.INTER_AREA)
        if (self.alpha is None or self.alpha.shape!=alpha.shape
            or np.mean(np.abs(gray.astype(np.float32)-self.gray))>35):
            self.gray,self.alpha=gray,alpha.copy()
            return alpha
        prev=self.gray
        flow=self.flow.calc(gray,prev,None)
        inv=self.flow.calc(prev,gray,None)
        yy,xx=np.mgrid[:wh[1],:wh[0]].astype(np.float32)
        X,Y=xx+flow[:,:,0],yy+flow[:,:,1]
        back=cv2.remap(inv,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        photo=cv2.remap(prev,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        valid=(X>=0)&(X<wh[0]-1)&(Y>=0)&(Y<wh[1]-1)
        trust=valid*np.clip(1-np.linalg.norm(flow+back,axis=-1)/1.5,0,1)
        trust=trust*np.clip(1-np.abs(photo.astype(np.float32)-gray)/24,0,1)
        f=cv2.resize(flow,(w,h),interpolation=cv2.INTER_LINEAR)
        f[:,:,0]*=w/wh[0]
        f[:,:,1]*=h/wh[1]
        confidence=cv2.resize(trust.astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
        # Warp in stripes so full-resolution coordinate grids are not retained.
        out=np.empty_like(alpha)
        x=np.arange(w,dtype=np.float32)[None,:]
        for start in range(0,h,256):
            end=min(h,start+256)
            y=np.arange(start,end,dtype=np.float32)[:,None]
            past=cv2.remap(self.alpha,x+f[start:end,:,0],y+f[start:end,:,1],
                           cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            a=alpha[start:end]
            weight=.5*confidence[start:end]*np.clip(1-np.abs(past-a)/.25,0,1)
            out[start:end]=np.clip(a+weight*(past-a),0,1)
        self.gray,self.alpha=gray,out
        return out
