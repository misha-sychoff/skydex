# N332 demod332.py : snyatie orbital'noj fazy s uzkoj polosy i korotkoe preobrazovanie Fur'e na shablon (cupy). Setka shestiugol'naya v ploskosti (z cos psi, z sin psi), z=2 pi f a.
import numpy as np,time,sys
def setka(z0,z1,mu=.75,ps0=None,dps=None):
    from scipy.special import j0
    from scipy.optimize import brentq
    R=brentq(lambda z:j0(z)**2-mu,1e-3,2.); dx=R*np.sqrt(3); dy=1.5*R; ny=int(z1/dy)+2; nx=int(z1/dx)+2; X=[]; Y=[]
    for j in range(-ny,ny+1):
        y=j*dy; x=(np.arange(-nx,nx+1)+.5*(j&1))*dx; q=np.hypot(x,y); k=(q>=z0-R)&(q<=z1+R)
        if ps0 is not None: k&=np.abs((np.arctan2(y,x)-ps0+np.pi)%(2*np.pi)-np.pi)<=dps
        X.append(x[k].astype(np.float32)); Y.append(np.full(int(k.sum()),y,np.float32))
    return np.concatenate(X),np.concatenate(Y),R
class Den:
    """odni sutki: t (s) ot nachala na obshchej faze orbity"""
    def __init__(s,cp,t,P,f0,de,m,N,chunk=20_000_000):
        t_=np.floor(t[0]); s.t_=t_; nb=N*m; S=cp.zeros(nb,cp.complex64); C=cp.zeros(nb,cp.int32)
        for a in range(0,len(t),chunk):
            q=cp.asarray(t[a:a+chunk]); i=((q-t_)/de).astype(cp.int32); ph=2*np.pi*((q*f0)%1.); S+=cp.bincount(i,cp.cos(ph).astype(cp.float32),minlength=nb)[:nb].astype(cp.float32)-1j*cp.bincount(i,cp.sin(ph).astype(cp.float32),minlength=nb)[:nb].astype(cp.float32); C+=cp.bincount(i,minlength=nb)[:nb].astype(cp.int32); del q,i,ph
        k=cp.flatnonzero(C); s.n=len(t); s.S=S[k]; tb=t_+(k+.5)*de; o=2*np.pi*((tb/P)%1.); s.s=cp.sin(o).astype(cp.float32); s.c=cp.cos(o).astype(cp.float32); g=(k//m).astype(cp.int32); s.st=cp.searchsorted(g,cp.arange(N+1,dtype=cp.int32)).astype(cp.int32); s.nb=int(len(k)); s.kk=k.astype(cp.float64); s.Ck=C[k].astype(cp.float64); s.de=de
KN="""int q=i/G, g=i%G; float re=0.f,im=0.f; for(int b=st[g];b<st[g+1];b++){ float ph=X[q]*sn[b]+Y[q]*cn[b]; float a=sinf(ph),c=cosf(ph); re+=S[b].real()*c-S[b].imag()*a; im+=S[b].real()*a+S[b].imag()*c; } z=complex<float>(re,im);"""
def poisk(T_,P,f1,f2,a0,a1,mu=.75,ps0=None,dps=None,pad=1.6,B=None,log=None,ves=True,z_=None,kd=2.2,sohr=None,po=False):
    """T_: spisok massivov vremen (sutki, ot obshchej fazy). -> verhushki po pachkam"""
    import cupy as cp,cupyx.scipy.fft as cf
    t0=time.time(); f0=(f1+f2)/2; zm=2*np.pi*f2*a1; de=min(.25,.28/(zm*2*np.pi/P+1e-9)); De=1/(kd*(f2-f1)); De=max(1,int(f0*De))/f0; m=max(1,int(round(De/de))); de=De/m; mx=max(t[-1]-np.floor(t[0]) for t in T_); N=min(a*2**b for a in (1,3,5,9) for b in range(4,20) if a*2**b>=mx*pad/De+2); D=[Den(cp,t,P,f0,de,m,N) for t in T_]; n=np.array([len(t) for t in T_],float); W=n/n.mean() if ves else np.ones(len(n))
    X,Y,R=setka(2*np.pi*f1*a0,zm,mu,ps0,dps) if z_ is None else z_; kr=int(np.ceil((f2-f1)/2*N*De)); ks=cp.concatenate([cp.arange(N-kr,N),cp.arange(0,kr+1)]); fr=np.arange(-kr,kr+1)/(N*De); fk=fr+f0; fk=np.r_[fk,(fk[1:]+fk[:-1])/2]
    for d in D:
        tb=(d.kk+.5)*d.de; W_=d.Ck/d.Ck.sum(); d.tc=float((tb*W_).sum()); d.cw=float((W_*cp.cos(2*np.pi*(tb-d.tc)/(N*De))).sum()); d.hw=float((W_*cp.cos(np.pi*(tb-d.tc)/(N*De))).sum()); d.rmp=cp.exp(2j*np.pi*cp.asarray(fr)*d.tc).astype(cp.complex64)[None]
    B=B or max(8,int(8e8/(16*N))); B=B or max(8,int(8e8/(16*N))); kn=cp.ElementwiseKernel('raw complex64 S, raw float32 sn, raw float32 cn, raw int32 st, raw float32 X, raw float32 Y, int32 G','complex64 z',KN,'dem332'); kp=cp.ElementwiseKernel('raw complex64 F, raw complex64 R, int32 N, int32 K, int32 M, float32 a, float32 b','float32 p','int w=2*M-1,r=i/w,j=i%w; if(j<M){ int k=j-K; complex<float> v=F[r*N+(k<0?k+N:k)]; p=(v.real()*v.real()+v.imag()*v.imag())*a; } else { int q=j-M,k=q-K,l=k+1; complex<float> v=F[r*N+(k<0?k+N:k)]*R[q]+F[r*N+(l<0?l+N:l)]*R[q+1]; p=(v.real()*v.real()+v.imag()*v.imag())*b; }','kp332'); O=[]; ur=None; SV=[]; M=2*kr+1; PO=[[] for _ in D]
    for q in range(0,len(X),B):
        x=cp.asarray(X[q:q+B]); y=cp.asarray(Y[q:q+B]); A=None
        for di,(d,w) in enumerate(zip(D,W)):
            z=kn(d.S,d.s,d.c,d.st,x,y,np.int32(N),size=len(x)*N).reshape(len(x),N); F=cf.fft(z,axis=1,overwrite_x=True); p=kp(F,d.rmp[0],np.int32(N),np.int32(kr),np.int32(M),np.float32(2*w/d.n),np.float32(w/d.n/(1+d.cw)),size=len(x)*(2*M-1)).reshape(len(x),2*M-1); 
            if po: jj=p.argmax(); PO[di].append(cp.stack([p.ravel()[jj]/np.float32(w),(jj%(2*M-1)).astype(cp.float32),(q+jj//(2*M-1)).astype(cp.float32)]))
            A=p if A is None else A+p; del z,F,p
        if ur is None: ur=float(A.mean())/(2*W.sum())
        j=int(A.argmax()); v=float(A.ravel()[j])/ur; i=j//len(fk); O.append((v,float(fk[j%len(fk)]),float(X[q+i]),float(Y[q+i])))
        if sohr:
            w=cp.flatnonzero(A>sohr*ur); SV.append(np.c_[cp.asnumpy(A.ravel()[w])/ur,cp.asnumpy(w%len(fk)),q+cp.asnumpy(w//len(fk))].astype(np.float64)); del w
        del A
        if log and (q//B)%log==0: g=max(O); print('  ',time.strftime('%H:%M:%S'),q,len(X),round(time.time()-t0),'s, max',round(g[0],1),'f',round(g[1],6),'a',round(np.hypot(g[2],g[3])/2/np.pi/g[1],4),'psi',round(float(np.arctan2(g[3],g[2])),3),flush=True)
    if sohr: SV=np.concatenate(SV); SV=np.c_[SV[:,0],fk[SV[:,1].astype(int)],X[SV[:,2].astype(int)],Y[SV[:,2].astype(int)]]
    pm=None
    if po:
        pm=[]
        for r in PO: r=cp.asnumpy(cp.stack(r)); j=int(r[:,0].argmax()); pm.append((float(r[j,0])/ur,float(fk[int(r[j,1])]),float(X[int(r[j,2])]),float(Y[int(r[j,2])])))
    return dict(po=pm,sv=SV,maks=np.array(O),D=len(T_),W=W.tolist(),n=n.tolist(),shab=len(X),ntr=float(len(X))*len(fk),N=N,De=De,de=de,ur=ur,sek=time.time()-t0,B=B)
