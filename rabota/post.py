
import numpy as np,glob,os,json,sys,pandas as pd,warnings; warnings.filterwarnings('ignore')
NC=45056; GK=1024
def sobrat(dirs,bur=()):
    fs=[f for d in dirs for f in sorted(glob.glob(d+'/S/*.npy')) if os.path.basename(f)[:-4] not in bur]; A=np.zeros((len(fs),2,13,NC),np.int16)
    for i,f in enumerate(fs): a=np.load(f); A[i,:,:a.shape[1]]=a
    return [os.path.basename(f)[:-4] for f in fs],A
def ogl(x,n):
    c=np.cumsum(np.pad(x,[(0,0)]*(x.ndim-1)+[(1,0)]),-1,dtype=np.float64); y=(c[...,n:]-c[...,:-n])/n; return y[...,::max(n//2,1)]
def poisk(ks,A,f,m,por=4.,porc=8.):
    R=[]; P=A.shape[0]
    for n in (1,4,16,64,256):
        st=max(n//2,1)
        for b in range(13):
            x=A[:,:,b].astype(np.float32)/20000; ok=np.abs(x).sum((1,2))>0
            if ok.sum()<20: continue
            y=ogl(x,n); mm=ogl(m.astype(np.float32),n)>.99; med=np.median(y[ok],0); r=y-med; sg=np.maximum(1.4826*np.median(np.abs(r[ok]),0),.0009/np.sqrt(n)); z=r/sg; z[:,:,~mm]=0; z[~ok]=0
            q=np.minimum(z[:,0],z[:,1]); s=(z[:,0]+z[:,1])/np.sqrt(2); i,c=np.nonzero((q>por)&(s>porc))
            for a,d in zip(i,c): R.append((ks[a],b,n,int(d*st),float(f[min(int(d*st+n//2),NC-1)]),round(float(z[a,0,d]),1),round(float(z[a,1,d]),1),round(float(r[a,0,d]),5),round(float(r[a,1,d]),5)))
            del x,y,r,z,q,s
    return pd.DataFrame(R,columns='kl luch n k f zx zy ax ay'.split())
def drugie(T,ks,A):
    I={k:i for i,k in enumerate(ks)}; o=[];p=[]
    for r in T.itertuples():
        a=slice(max(r.k-0,0),r.k+r.n); x=A[I[r.kl],:,:,a].astype(np.float32).mean(-1)/20000; y=x.mean(0); s=.0009/np.sqrt(2*r.n); w=np.delete(y,r.luch); w=w[w!=0]; o.append(round(float(np.sort(w)[-1]/max((r.ax+r.ay)/2,1e-6)),2) if len(w) else 0)
        v=A[:,:,r.luch,a].astype(np.float32).mean((1,2))/20000; p.append(int((v>.5*(r.ax+r.ay)/2).sum()))
    T['drug']=o; T['nav']=p; return T
