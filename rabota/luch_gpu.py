# N308: to zhe, chto luch.py (norm, poisk), no na videokarte. Rezultat v tom zhe vide.
import time,numpy as np,torch,requests,luch
from luch import NC,GK
D='cuda'
def med0(x):
    s=x.sort(0).values; n=x.shape[0]; return (s[n//2]+s[(n-1)//2])*.5
def norm_g(a):
    """a: tenzor (strok, kanal) na karte"""
    m=med0(a[::3]); ng=NC//GK; q=m.view(ng,GK); g=med0(q[:,100:924].T); sh=med0(q/g[:,None].clamp(min=1e-9)); b=g.repeat_interleave(GK)*sh.repeat(ng); bm=med0(b[b>0]) if (b>0).any() else torch.tensor(1.,device=D); b=torch.where(b>0,b,bm)
    y=a/b; s=y.mean(0); v=(y-s).view(a.shape[0],ng,GK); w=v[:,:,62:962:6]; k=w.shape[2]; v=v-w.kthvalue(k//2+1,2).values[:,:,None]; return s,v.view(a.shape)
def blok(x,nt,nf,sd=0):
    T,F=x.shape[-2:]; x=x[...,sd:]; F-=sd; t=T//nt; f=F//nf; return x[...,:t*nt,:f*nf].reshape(x.shape[:-2]+(t,nt,f,nf)).mean((-3,-1))
def poisk_g(V,H,sos,por=8.,maks=200,nsob=400):
    """V: tenzor (2, luchej, strok, kanal)"""
    f,m=luch.maska(H); ts=H['tsamp']; df=abs(H['foff'])*1e3; mt=torch.from_numpy(m).to(D); x0=(V[0]+V[1])*.5; x0[:,:,~mt]=0; mk0=mt[None].float(); S=torch.from_numpy(sos).to(D); O=[]; no=0
    def razb(x,nt,nf,sd):
        nonlocal no
        C=med0(x); d=x-C; mk=(blok(mk0,1,nf,sd)[0]>.7)[:d.shape[2]]; y=d[:,:,mk]; y=y.reshape(y.shape[0],-1); y=y[:,::max(1,y.shape[1]//200000)]; mm=y.median(1).values; sg=(1.4826*(y-mm[:,None]).abs().median(1).values).clamp(min=float(1/np.sqrt(2*df*1e3*nf*ts*nt))); Z=d/sg[:,None,None]; Z[:,:,~mk]=0
        i=(Z>por).nonzero()
        if not len(i): return
        z=Z[i[:,0],i[:,1],i[:,2]]
        if len(i)>20000: j=z.topk(20000).indices; i=i[j]; z=z[j]
        A=Z[:,i[:,1],i[:,2]]; A=torch.where(S[:,i[:,0]],torch.zeros((),device=D),A); pl=A.max(0).values; o1=A.abs().sort(0,descending=True).values[1]; am=d[i[:,0],i[:,1],i[:,2]]; c=C[i[:,1],i[:,2]]; ok=~((pl>3)|(pl>.1*z)|(o1>4)|(c.abs()>.2*am)); no+=int(ok.sum()); j=ok.nonzero()[:,0]
        if not len(j): return
        if len(j)>nsob: j=j[z[j].topk(nsob).indices]
        for (b,t,k),zz,p,o,a,cc in zip(i[j].tolist(),z[j].tolist(),pl[j].tolist(),o1[j].tolist(),am[j].tolist(),c[j].tolist()): O.append((b,t,k,nt,nf,sd,zz,p,o,a,cc))
    a2=blok(x0,1,2); a4=blok(a2,1,2); razb(a4,1,4,0); razb(blok(a2,1,2,1),1,4,2); razb(blok(a4,1,8),1,32,0); razb(blok(a4,1,8,4),1,32,16)
    b4=blok(x0,4,1); razb(b4,4,1,0); b48=blok(b4,1,8); razb(b48,4,8,0); razb(blok(b4,1,8,4),4,8,4); c=blok(b4,4,1); razb(c,16,1,0); c8=blok(b48,4,1); razb(c8,16,8,0); razb(blok(c,1,8,4),16,8,4); razb(blok(c,4,1),64,1,0); razb(blok(c8,4,1),64,8,0)
    for w in (8,32):
        for sd in (0,w//2): razb(blok(b48,1,w,sd),4,8*w,sd*8); razb(blok(c8,1,w,sd),16,8*w,sd*8); razb(blok(c8,4,w,sd),64,8*w,sd*8)
    O.sort(key=lambda o:-o[6]); R=[]
    for b,t,k,nt,nf,sd,zz,p,o,a,cc in O[:6000]:
        fr=round(float(f[min(sd+k*nf+nf//2,NC-1)]),5); w=round(float(nf*df),2); t0=round(float(t*nt*ts),1); dt=round(float(nt*ts),1)
        if any(r[1]==b and abs(r[2]-fr)<max(r[3],w,60.)*1e-3 and abs(r[4]-t0)<max(r[5],dt,20.) for r in R): continue
        X,Y=[float(V[q,b,t*nt:(t+1)*nt,sd+k*nf:sd+(k+1)*nf].mean()) for q in (0,1)]; R.append(('i',b,fr,w,t0,dt,round(zz,1),round(p,1),round(o,1),round(a,5),round(X/(X+Y),2) if X+Y>0 else -9.,round(cc,5)))
        if len(R)>=maks: break
    return R,no
def skach(L,pot=12):
    ses=requests.Session(); ses.mount('http://',requests.adapters.HTTPAdapter(pool_maxsize=pot)); t0=time.time()
    with luch.ThreadPoolExecutor(pot) as ex: R=list(ex.map(lambda x: luch.chit(x[3],ses),L))
    return R,round(time.time()-t0,1)
def schet(L,R,podlog=None):
    t1=time.time(); nn=[a.shape[1] for a,H in R if a is not None]; nm=int(np.median(nn)) if nn else 0; tt=[H['tstart'] for a,H in R if a is not None]; tm=np.median(tt) if tt else 0
    ok=[k for k,(a,H) in enumerate(R) if a is not None and a.shape[1]>=max(60,.93*nm) and abs(H['tstart']-tm)*86400<.3]
    if len(ok)<8: return None,dict(luchej=len(ok)),None
    nt=min(R[k][0].shape[1] for k in ok); H=R[ok[0]][1]; ra=np.radians([L[k][1] for k in ok]); de=np.radians([L[k][2] for k in ok]); c=np.sin(de)[:,None]*np.sin(de)+np.cos(de)[:,None]*np.cos(de)*np.cos(ra[:,None]-ra); sos=np.degrees(np.arccos(np.clip(c,-1,1)))<.6
    vv=podlog([R[k][0] for k in ok],H,nt) if podlog else None; S=[]; fon=[]; V=torch.empty((2,len(ok),nt,NC),device=D)
    for j,k in enumerate(ok):
        a=torch.from_numpy(R[k][0][:,:nt].copy()).to(D)
        for q in (0,1): s,v=norm_g(a[q]); S.append(s); V[q,j]=v
        fon.append([round(float(med0(a[q,::7].reshape(-1)[::5])),0) for q in (0,1)])
    s=torch.stack(S).cpu().numpy().reshape(len(ok),2,NC).transpose(1,0,2); s=s/np.maximum(luch.bmed(s,1025),.05)-1; t2=time.time(); ev,no=poisk_g(V,H,sos); del V
    inf=dict(luchej=len(ok),nt=nt,tst=round(float(H['tstart']),6),ist=H['source_name'],fch=H['fch1'],n=no,fon=fon,uz=[L[k][0] for k in ok],nrm=round(t2-t1,1),psk=round(time.time()-t2,1),podlog=vv); return [(L[ok[e[1]]][0],)+e for e in ev],inf,s
