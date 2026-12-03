"""Experimental RGB-guided alpha refinement, preserving the existing uncertainty gate."""
import cv2
import numpy as np

def refine_rgb(rgb, alpha):
    h,w=alpha.shape
    r=max(2,round(max(w,h)/512))
    window=(2*r+1,2*r+1)
    out=np.empty_like(alpha)
    for start in range(0,h,256):
        end=min(h,start+256)
        lo=max(0,start-2*r);hi=min(h,end+2*r)
        p=alpha[lo:hi]
        I=rgb[lo:hi].astype(np.float32)/255
        def box(x):
            return cv2.boxFilter(x,-1,window,normalize=True,borderType=cv2.BORDER_REFLECT)
        m=box(I)
        mp=box(p)
        cov=box(I*p[...,None])-m*mp[...,None]
        a,b,c=np.moveaxis(I,-1,0);ma,mb,mc=np.moveaxis(m,-1,0)
        # Regularized symmetric 3x3 covariance, solved by cofactors.
        aa=np.maximum(box(a*a)-ma*ma,0)+.001
        bb=np.maximum(box(b*b)-mb*mb,0)+.001
        cc=np.maximum(box(c*c)-mc*mc,0)+.001
        ab=box(a*b)-ma*mb;ac=box(a*c)-ma*mc;bc=box(b*c)-mb*mc
        A=bb*cc-bc*bc; B=ac*bc-ab*cc; C=ab*bc-ac*bb
        D=aa*cc-ac*ac; E=ab*ac-aa*bc; F=aa*bb-ab*ab
        det=np.maximum(aa*A+ab*B+ac*C,1e-12)
        u,v,z=np.moveaxis(cov,-1,0)
        coeff=np.stack([(A*u+B*v+C*z)/det,(B*u+D*v+E*z)/det,(C*u+E*v+F*z)/det],axis=-1)
        intercept=mp-np.sum(coeff*m,axis=-1)
        q=np.clip(np.sum(box(coeff)*I,axis=-1)+box(intercept),0,1)
        band=cv2.dilate(((p>.02)&(p<.98)).astype(np.uint8),None,iterations=r).astype(bool)
        s=slice(start-lo,end-lo)
        out[start:end]=np.where(band[s],q[s],p[s])
    return out
