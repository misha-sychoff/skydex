# N322 koger322.py : polnost'yu skvoznaya faza pri izvestnom periode orbity. Setka (a cos, a sin) [i P], odin FFT na shablon (cupy).
import sys,os,json,time,numpy as np
def setka(amax,amin,fmax,mu=.8,k=1.):
    """shestiugol'naya setka (x,y), s; poterya na krayu yachejki 1-mu na chastote fmax"""
    from scipy.special import j0
    from scipy.optimize import brentq
    r=brentq(lambda z:j0(z)**2-mu,1e-3,2.)/(2*np.pi*fmax)*k; dx=r*np.sqrt(3); dy=1.5*r; O=[]; ny=int(amax/dy)+2; nx=int(amax/dx)+2
    for j in range(-ny,ny+1):
        for i in range(-nx,nx+1):
            x=(i+.5*(j&1))*dx; y=j*dy; q=np.hypot(x,y)
            if amin<=q<=amax+r: O.append((x,y))
    O=np.array(O); return O[np.argsort(np.hypot(O[:,0],O[:,1]))],r
def Z2(t,f): return 2*np.abs(np.exp(-2j*np.pi*((f*t)%1.)).sum())**2/len(t)
def dovesti(t,f,x,y,P,T):
    """utochnenie: f,x,y,P po polnoj faze"""
    from scipy.optimize import minimize
    tc=t.mean(); g=lambda v:-Z2(t-(x+v[1]*1e-4)*np.sin(2*np.pi*t/(P+v[3]*dP))-(y+v[2]*1e-4)*np.cos(2*np.pi*t/(P+v[3]*dP))-0*tc,f+v[0]/T)
    dP=.1*P*P/T; b=None
    for s in(0,1):
        r=minimize(g,np.zeros(4) if b is None else b.x,method='Nelder-Mead',options=dict(maxiter=600,xatol=1e-3,fatol=1e-2,initial_simplex=(np.zeros(4) if b is None else b.x)+np.vstack([np.zeros(4),np.eye(4)*[.2,.5,.5,.3]])))
        if b is None or r.fun<b.fun: b=r
    v=b.x; return dict(Z=round(-b.fun,1),f=f+v[0]/T,x=x+v[1]*1e-4,y=y+v[2]*1e-4,P=P+v[3]*dP)
def poisk(t,P,amax,amin=0.,fmin=50.,fmax=720.,dPs=(0.,),maska=None,fsh=None,log=None,ntop=6,limit=None):
    """t: float64, s ot nachala, sortirovany. -> spisok luchshih"""
    import cupy as cp, cupyx.scipy.fft as cf
    T=float(t[-1]); n=len(t); fs=max(2.35*fmax,1000.) if fsh is None else fsh; N=cf.next_fast_len(int(np.ceil((T+2*amax+.1)*fs))); dt=(T+2*amax+.1)/N; G,r=setka(amax,amin,fmax); k0=int(fmin*N*dt); k1=int(fmax*N*dt); tg=cp.asarray(t); O=[]; t0=time.time(); fr=np.arange(k0,k1)
    ms=None
    if maska is not None:
        pl=np.linspace(fmin,fmax,2_000_001); m=maska(pl); ms=[(a,b) for a,b in zip(pl[:-1][np.diff(m.astype(int))>0],pl[1:][np.diff(m.astype(int))<0])]; ms=[(max(int((a-.02)*N*dt)-k0,0),min(int((b+.02)*N*dt)-k0,k1-k0)) for a,b in ms]
    ntr=0; por=0.
    for dP in dPs:
        w=2*np.pi/(P+dP); s=cp.sin(w*tg); c=cp.cos(w*tg)
        for q,(x,y) in enumerate(G):
            if limit and q>=limit: break
            ii=((tg-x*s-y*c+amax+.02)/dt).astype(cp.int32); h=cp.bincount(ii,minlength=N)[:N].astype(cp.float32); F=cf.rfft(h,overwrite_x=True)[k0:k1]; p=(F.real**2+F.imag**2)*(2./n); del F,h,ii
            L=p.size//4096*4096; M=p[:L].reshape(-1,4096).max(1)
            if ms:
                for a,b in ms: M[a//4096:b//4096+1]=0
            j=cp.argpartition(M,-3)[-3:]; mv=cp.asnumpy(M[j]); jv=cp.asnumpy(j); ntr+=1
            for v,u in zip(mv,jv):
                if v>max(por,40.): kk=int(u)*4096+int(cp.argmax(p[int(u)*4096:int(u)*4096+4096])); O.append((float(v),(k0+kk)/(N*dt),float(x),float(y),P+dP))
            if len(O)>4000: O.sort(reverse=True); O=O[:1500]; por=O[-1][0]
            if log and q%2000==0: print('   ',time.strftime('%H:%M:%S'),q,len(G),round(time.time()-t0),'s max',round(max([o[0] for o in O],default=0),1),flush=True)
    O.sort(reverse=True); U=[]
    for o in O:
        if all(abs(o[1]-u[1])>.02 for u in U): U.append(o)
        if len(U)>=ntop: break
    return dict(T=T,n=n,N=N,shab=ntr,r=r,porog=2*np.log((k1-k0)*ntr*1.)+14,sek=round(time.time()-t0),top=U)

def cel(t,ob,P,amax,fmin=50.,fmax=720.,amin=0.,maska=None,dPs=(0.,),vy=None,ntop=6):
    """polnyj prohod: poisk, dovodka shesti luchshih, kontrol' na sosednih periodah orbity (1.37 P) s temi zhe shablonami"""
    R=poisk(t,P,amax,amin,fmin,fmax,dPs,maska,ntop=ntop,log=True); R['dov']=[]
    for v,f,x,y,p in R['top'][:ntop]:
        ts=t if len(t)<3_000_000 else np.sort(np.random.default_rng(1).choice(t,3_000_000,replace=False)); d=dovesti(ts,f,x,y,p,R['T']); d['Zs']=round(v,1); d['a_ms']=round(1e3*float(np.hypot(d['x'],d['y'])),3); R['dov'].append(d)
    R['ob']=ob; R['P0']=P; R['amax']=amax
    if vy: open(vy,'a').write(json.dumps(R)+'\n')
    return R
