# PRAVKA Fable 2.01.2027: vezde vl==-1 vmesto vl<0 (teni podsadok vl==-2 v kazhdom desyatom kuske schitalis' nastoyashchimi sobytiyami); edinicy potoka ispravleny v nevozm343.Kusok.
# N343 linz343.py : zvezda ravno yarche vo vseh cvetah odin raz za pyat' let (gravitacionnaya linza). python3 linz343.py karta sud linz.pkl <processov>
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,glob,pickle,time,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import nevozm343 as NV, sud343 as SU, prov343 as PV
def odin(a):
    f,o,M=a; c=os.path.basename(f)[:-4]
    try:
        s=NV.Kusok(f); d=SU.chit(o)
        if d is None or not s.n or len(d['X'])!=s.n: return []
        P=M.predict_proba(d['X'])[:,1]; V=s.V; R=[]
        for i in np.flatnonzero((P>.3)&(V['vl']==-1)&(d['V']['gr']<.5)&(V['zn']>0)):
            F,E=s.cveta(i); Tb=V['Tb'][i].astype(float); k=np.isfinite(F)&(Tb>5)&(E<.3*np.maximum(F,1e-9))
            if k.sum()<2: continue
            g=F[k]/Tb[k]; e=E[k]/Tb[k]; m=(g/e**2).sum()/(1/e**2).sum()
            if m<.12: continue
            c2=float((((g-m)/np.hypot(e,.05*(1+m)))**2).sum()/(k.sum()-1))
            if c2>4: continue
            R.append(dict(c=c,i=int(i),id=f'{c}_l{i}',P=float(P[i]),ra=float(V['ra'][i]),de=float(V['de'][i]),S=float(V['S'][i]),t0=float(V['t0'][i]),t1=float(V['t1'][i]),us=float(1+m),c2=c2,npol=int(k.sum()),pol=''.join('grizy'[q] for q in np.flatnonzero(k)),g=np.round(1+g,2).tolist(),Tmx=float(Tb.max()),**PV.vne(s,i,-m)))
        return R
    except Exception as ex: return [dict(c=c,osh=repr(ex)[:100])]
if __name__=='__main__':
    from multiprocessing import get_context
    pap,sud,vyh,np_=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); M=pickle.load(open(sud+'/sudya.pkl','rb'))['A']; Z=[(f,f"{sud}/prz/{os.path.basename(f)}",M) for f in sorted(glob.glob(pap+'/*.npz')) if '.ch.' not in f]; Z=[z for z in Z if os.path.exists(z[1])]; t0=time.time()
    with get_context('fork').Pool(np_) as p: R=[x for y in p.imap_unordered(odin,Z,chunksize=4) for x in y]
    W=pd.DataFrame(R); W.to_pickle(vyh); print(len(Z),'kuskov',len(W),'ravnyh usilenij',round(time.time()-t0),'s osh',int(W.osh.notna().sum()) if 'osh' in W else 0)
