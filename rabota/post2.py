
# N308 post2: postoyannaya polosa v odnom luche, dvojnaya raznost' (minus tot zhe luch v drugih navedeniyah dnya, minus drugie luchi togo zhe navedeniya) i mestnyj fon
import numpy as np,glob,os,sys,pandas as pd,warnings,cv2; warnings.filterwarnings('ignore')
NC=45056; GK=1024
def filtr_med(x,w):
    """begushchaya mediana po poslednej osi, okno w, cherez prorezhivanie"""
    k=max(1,w//16); m=x.shape[-1]//k; y=np.median(x[...,:m*k].reshape(x.shape[:-1]+(m,k)),-1); h=max(1,(w//k)//2); yp=np.pad(y,[(0,0)]*(x.ndim-1)+[(h,h)],mode='edge'); s=np.lib.stride_tricks.sliding_window_view(yp,2*h+1,axis=-1); z=np.median(s,-1); xc=(np.arange(m)+.5)*k-.5; i=np.arange(x.shape[-1]); return np.stack([np.interp(i,xc,q) for q in z.reshape(-1,m)]).reshape(x.shape).astype(np.float32)
def den(ks,A,f,mk,por=8.,porp=3.,inj=None):
    """A: (navedenij, 2, 13, NC) int16 odnogo dnya"""
    N=len(ks); x=A.astype(np.float32)/20000.; est=np.abs(x).sum(-1)>0
    if inj is not None:
        for (a,b,k0,n,am,px) in inj:
            for q,p in ((0,px),(1,1-px)): x[a,q,b,k0:k0+n]+=2*p*am
    R=[]
    for b in range(13):
        for q in (0,1):
            e=est[:,q,b]
            if e.sum()>=8: x[e,q,b]-=np.median(x[e,q,b],0)
    for a in range(N):
        y=x[a]; e=est[a].all(0)
        if e.sum()<8: continue
        y=y-np.median(y[:,e],1)[:,None]; y[:,~e]=0; y[...,~mk]=0
        for n in (1,4,16,64,256):
            st=max(n//2,1); c=np.cumsum(np.pad(y,[(0,0),(0,0),(1,0)]),-1,dtype=np.float64); v=((c[...,n:]-c[...,:-n])/n)[...,::st].astype(np.float32); mm=np.convolve(mk.astype(np.float32),np.ones(n)/n,'valid')[::st]>.97; v[...,~mm]=0
            v=v-filtr_med(v,129 if n<64 else 65); ab=np.abs(v); s=1.4826*filtr_med(ab,257 if n<64 else 129); s=np.maximum(s,.0012/np.sqrt(n)); z=v/s; z[...,~mm]=0; S=(z[0]+z[1])/np.sqrt(2); mi=np.minimum(z[0],z[1]); i,j=np.nonzero((S>por)&(mi>porp)&e[:,None])
            for bb,d in zip(i,j):
                w=np.delete((v[0,:,d]+v[1,:,d])/2,bb); aa=float((v[0,bb,d]+v[1,bb,d])/2); R.append((ks[a],int(bb),n,int(d*st),float(f[min(int(d*st+n//2),NC-1)]),round(float(z[0,bb,d]),1),round(float(z[1,bb,d]),1),round(aa,5),round(float(v[0,bb,d]/(v[0,bb,d]+v[1,bb,d])),2),round(float(np.abs(w).max()/aa),2)))
    return pd.DataFrame(R,columns='kl luch n k f zx zy am xx drug'.split())
def svesti(T,shag=.03,npovt=3):
    """odno sobytie na mesto; skol'ko navedenij togo zhe nabora imeyut sobytie na toj zhe chastote"""
    if not len(T): return T
    T=T.assign(s=(T.zx+T.zy)/np.sqrt(2)).sort_values('s',ascending=False); O=[]; T['kk']=T.f.round(2); G=T.drop_duplicates(['kl','luch','kk']); f=T.f.values; k=pd.factorize(T.kl)[0]; o=np.argsort(f); fs=f[o]; kk=k[o]; a=np.searchsorted(fs,G.f.values-shag); b=np.searchsorted(fs,G.f.values+shag); G=G.assign(nav=[len(set(kk[i:j])) for i,j in zip(a,b)]); return G
