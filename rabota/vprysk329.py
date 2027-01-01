# N329: vprysk: -15 mkK v krugah radiusa R Mpk vokrug kazhdoj galaktiki sloya (bez slozheniya pri nalozhenii) -> ta zhe cepochka (HP) -> skol'ko ostalos'
import os,sys,json,numpy as np,pandas as pd; os.environ.setdefault('HP','2.1'); sys.path.insert(0,'/content/g329'); import relikt329b as B; import scipy.fft as sf
T,ok=B.karty(); de,rr=B.dec(),B.ra(); cd=np.cos(np.radians(de)); st=B.K/120.
from astropy.coordinates import SkyCoord; import astropy.units as u
gb=np.empty((B.NY,B.NX),np.float32); X,Y=np.meshgrid(rr,de)
for j in range(0,B.NY,200): gb[j:j+200]=SkyCoord(X[j:j+200]*u.deg,Y[j:j+200]*u.deg).galactic.b.deg
ok=ok&(np.abs(gb)>25)&(de[:,None]<21.)&(de[:,None]>-61.5); P=pd.read_parquet(B.G+'yarkie.parquet'); xc=lambda a: ((21601-1-((np.asarray(a)+180)%360-180)*120.)-(B.K-1)/2)/B.K; msk=ok.copy(); B.krugi(msk,xc(P.ra),P.de.values.astype(float),np.full(len(P),8/60.),de,cd,B.NX,st); FM=sf.rfft(msk.astype(np.float32),axis=1,workers=4)
C=pd.read_parquet(B.G+'kat.parquet'); C=C[C.vyb=='1_2M++']; HP=float(os.environ['HP'])
for (c0,c1) in B.SL:
    q=C[(C.cz>=c0)&(C.cz<c1)]; D=q.cz.values/B.H0
    for RM in (1.,3.):
        t=np.ones((B.NY,B.NX),bool); r=np.degrees(RM/D); k0=r<15; B.krugi(t,xc(q.ra.values[k0]),q.de.values[k0].astype(float),r[k0],de,cd,B.NX,st); S=np.where(t,0.,-15.); m0=(S*msk*cd[:,None]).sum()/(msk*cd[:,None]).sum(); S0=S-m0; S1=S0-B.sglad(S0,msk,de,HP) if HP>0 else S0; o=[]
        for (a,b) in B.KO:
            r0,r1=np.degrees(a/D),np.degrees(b/D); k=(r1<15)&(r1>2.5/60); W=np.zeros((B.NY,B.NX)); B.risuj(W,xc(q.ra.values[k]),q.de.values[k].astype(float),r0[k],r1[k],de,B.NX,st); N=(W*msk).sum(); e=[]
            for s in (S0,S1):
                FT=sf.rfft(np.where(msk,s,0).astype(np.float32),axis=1,workers=4); c=sf.irfft((np.conj(sf.rfft(W,axis=1,workers=4))*FT).sum(0),B.NX)/np.maximum(sf.irfft((np.conj(sf.rfft(W,axis=1,workers=4))*FM).sum(0),B.NX),1e-9); e.append(c[0]-c[150:-150].mean())
            o.append((a,b,round(float(e[0]),2),round(float(e[1]),2)))
        print('sloj',c0,c1,'krug do',RM,'Mpk, zanyato %.2f'%float((~t&msk).sum()/msk.sum()),'| kol\'co: bez fil\'tra, s fil\'trom:',o,flush=True)
