import numpy as np,cv2
def u8(L):
    X=np.stack(L); O=np.zeros(X.shape,np.uint8)
    for i,x in enumerate(X):
        z=x[::4,::4]; z=z[z>0]
        if len(z): O[i]=np.where(x>0,np.clip(np.rint(x*(100./max(float(np.median(z)),1.))),1,255),0).astype(np.uint8)
    return O
def filtr(a,n=8):
    v=(a>0).astype(np.float32); h,w=a.shape[0]//n,a.shape[1]//n; b=cv2.resize(a[:h*n,:w*n].astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); v=cv2.resize(v[:h*n,:w*n],(w,h),interpolation=cv2.INTER_AREA); m=v>.98; b=np.where(m,b,0); f=lambda x,s: cv2.GaussianBlur(x,(0,0),s); mf=m.astype(np.float32); lo=f(b,8.)/np.maximum(f(mf,8.),1e-3); d=(f(b,1.)/np.maximum(f(mf,1.),1e-3)-lo)*mf; s=np.sqrt(f(d*d,12.)/np.maximum(f(mf,12.),1e-3))+1e-3; return np.clip(d/s,-3,3)*cv2.erode(m.astype(np.uint8),np.ones((5,5),np.uint8))
def grubo(a,b,md=75,n=8):
    """sdvig (dy,dx) v polnyh tochkah: b(p+d)=a(p)"""
    A,B=filtr(a,n),filtr(b,n); h,w=cv2.getOptimalDFTSize(A.shape[0]+md),cv2.getOptimalDFTSize(A.shape[1]+md); X=np.fft.irfft2(np.conj(np.fft.rfft2(A,(h,w)))*np.fft.rfft2(B,(h,w)),(h,w)); iy=np.r_[0:md+1,h-md:h]; ix=np.r_[0:md+1,w-md:w]; X=X[iy][:,ix]; sm=cv2.GaussianBlur(X.astype(np.float32),(0,0),.7); k=int(sm.argmax()); y,x=divmod(k,X.shape[1]); z=(sm.flat[k]-np.median(sm))/(1.48*np.median(np.abs(sm-np.median(sm)))+1e-9); return int((y if y<=md else y-2*md-1)*n),int((x if x<=md else x-2*md-1)*n),float(z)
