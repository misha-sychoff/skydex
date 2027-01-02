# N343 pod343.py : podgonka kazhdoj vspyshki obrazcami (sverhnovye, TDE, karlikovye novye i dr.). import pod343 as PD; T=PD.vse(S,W)
import numpy as np,pandas as pd,os,pickle,sys
import klass343 as KL
class Obr:
    def __init__(s,f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'shab.npz')):
        z=np.load(f); s.F=np.nan_to_num(z['F']); s.K=z['K']; s.Z=z['Z']; s.PH=z['PH']; s.im=[str(x) for x in z['im']]; s.M=z['M']; s.sg=z['sg']; s.imk=[str(x) for x in z['imk']]; s.gr=np.array([x.split()[0] for x in s.im]); s.grk=np.array([' '.join(x.split()[:2]) for x in s.imk])
def tochki(R,pol=.05):
    """nochi x cveta: vremya, polosa, potok, oshibka s dobavkoj razbrosa; dni -70 ... +260 vokrug vspyshki"""
    L=KL.noch_bin(R['kr'],R['zn']); Y=[x for x in L if x[2]>5*x[3] and R['t0']-3<=x[0]<=R['t1']+3]
    if not Y: return None
    a,b=min(x[0] for x in Y),max(x[0] for x in Y); L=[x for x in L if a-70<=x[0]<=b+200]; t=np.array([x[0] for x in L]); c=np.array([x[1] for x in L]); f=np.array([x[2] for x in L]); e=np.array([x[3] for x in L]); return t,c,f,np.sqrt(e**2+(pol*np.abs(f))**2+.5**2),a,b
def podgon(O,R,zh=None,dzh=.02,shag=1.):
    p=tochki(R)
    if p is None: return None
    t,c,f,e,a,b=p; n=len(t); w=1/e**2; T0=np.arange(a-40,b+15,shag); ix=np.clip(np.round(t[None]-T0[:,None]).astype(int)-int(O.PH[0]),-1,len(O.PH)-1); ch0=(f*f*w).sum(); o=dict(ntoch=n,nvid=int((f>5*e).sum()),ch0=ch0)
    def reshi(F,pr):
        """F[k,z,faza,c] -> chi2 po (k,z,t0)"""
        M=F[:,:,np.maximum(ix,0),c[None]]*(ix>=0); A=(M*f*w).sum(-1); B=(M*M*w).sum(-1); q=np.where(B>0,A/np.maximum(B,1e-30),0.)
        if pr is not None:
            d=np.clip(-2.5*np.log10(np.maximum(q,1e-9)),-2.5*pr[:,None,None],2.5*pr[:,None,None]); q=10**(-.4*d); x=ch0-2*q*A+q*q*B+(d/pr[:,None,None])**2; return x,q,d
        q=np.maximum(q,0); return ch0-2*q*A+q*q*B,q,None
    X,q,d=reshi(O.F,O.sg); 
    if zh is not None and zh==zh: k=np.abs(O.Z-zh)<=max(dzh,np.abs(O.Z-zh).min()+1e-6); Xz=X[:,k]; j=np.unravel_index(np.argmin(Xz),Xz.shape); o.update(cz=float(Xz[j]),tz=O.im[j[0]],zhz=float(O.Z[k][j[1]]),dMz=float(d[:,k][j]))
    m=X.min((1,2)); G={}
    for g in dict.fromkeys(O.gr): k=np.flatnonzero(O.gr==g); G[g]=float(m[k].min())
    j=np.unravel_index(np.argmin(X),X.shape); o.update(cs=float(X[j]),ts=O.im[j[0]],zfit=float(O.Z[j[1]]),Mfit=float(O.M[j[0]]+d[j]),tpik=float(T0[j[2]]))
    Y,qk,_=reshi(O.K[:,None],None); mk=Y.min((1,2)); j=int(np.argmin(mk)); o.update(ck=float(mk[j]),tk=O.imk[j]); 
    for g in dict.fromkeys(O.grk): G[g]=float(mk[O.grk==g].min())
    o['ckn']=min([v for g,v in G.items() if g=='karlikovaya novaya'] or [9e9]); sn=[v for g,v in G.items() if g in ('Ia','Ia-91bg','Ia-91t','II','II-87A','IIb','Ib','Ic','Ic-BL','IIn')]; o['csn']=min(sn); o['cslsn']=G.get('SLSN',9e9); o['ctde']=G.get('TDE',9e9); o['cia']=min(G[g] for g in ('Ia','Ia-91bg','Ia-91t')); o['G']=G; return o
def vse(S,W,zh=None,O=None):
    O=O or Obr(); R=[]
    for r in W.itertuples():
        try: x=podgon(O,S['R'][r.id],None if zh is None else zh.get(r.id)); 
        except Exception as ex: x=dict(osh=repr(ex)[:90])
        R.append(dict(id=r.id,**{k:v for k,v in (x or {}).items() if k!='G'}))
    return pd.DataFrame(R)
