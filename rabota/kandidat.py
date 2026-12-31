# N314: kandidat.py <spisok.parquet> <gid> <f0> <polushirina Gc> <vyhod.pkl> <processov> : uzkaya polosa po kuskam 512 s, baricentr i pribor, 7 blokov, dve energii
import sys,os,json,time,pickle,numpy as np,pandas as pd,requests
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import nic,volchok2 as v2
from multiprocessing import get_context
gid=int(sys.argv[2]); f0=float(sys.argv[3]); W=float(sys.argv[4]); T=512.
def polosa(y,f0,W,T):
    nb=int(np.ceil(4*W*T)); k=(y/T*nb).astype(int); g=(k>=0)&(k<nb); k=k[g]; ph=np.exp(-2j*np.pi*((f0*y[g])%1.)); s=np.bincount(k,ph.real,nb)+1j*np.bincount(k,ph.imag,nb); F=np.fft.fftshift(np.fft.fft(s)); m=nb//2; kk=int(W*T); return F[m-kk:m+kk+1].astype(np.complex64)
def odin(r):
    try:
        S=requests.Session(); S.headers.update({'User-Agent':'python-requests (citizen astronomy research)'}); z=np.load(os.path.join(os.path.dirname(os.path.abspath(nic.__file__)),'zem.npz')); v2.GZ,v2.ZZ=z['g'],z['z']
        for po in range(4):
            b=S.get(v2.B0+r['k'],timeout=600)
            if b.status_code==200: break
            time.sleep(3)
        nid=r['p'].rstrip('/').split('/')[-1]; o=S.get(v2.B0+r['p']+f'auxil/ni{nid}.orb.gz',timeout=60).content; O=[]
        h,t,pi,dd,G=nic.sobyt(b.content); to,Xo=nic.orbita(o); q=np.argsort(t,kind='stable'); t=t[q]
        for a0,L,x,p_,d in v2.kuski(r,b.content,o,mn=60):
            # pribornoe vremya: obratno ot popravki
            u,rI,rE=v2.bari(r,t,to,Xo); w=np.minimum(np.arange(a0,a0+L+1.5,1.),u[-1]); c=rI(w)+rE(w); tt=(x-0.); y=x-(np.interp(a0+x,w,c)-c[0])
            R=dict(o=nid,t0=a0,L=L,n=len(x),b=polosa(x,f0,W,T),tp=polosa(y,f0,W,T),h=polosa(x[p_>=200],f0,W,T),nh=int((p_>=200).sum()),mpu=np.stack([polosa(x[(d//10)==k],f0,W,T) for k in range(7)]),nm=[int(((d//10)==k).sum()) for k in range(7)],v=float((c[-1]-c[0])/max(1e-9,w[-1]-w[0])),lc=np.bincount((x/16).astype(int).clip(0,31),minlength=32).tolist(),det=np.bincount(d,minlength=70).max()/max(1,len(d))); O.append(R)
        return O
    except Exception as ex: return [dict(o=r['p'],er=repr(ex)[:150])]
if __name__=='__main__':
    L=pd.read_parquet(sys.argv[1]); L=L[(L.gid==gid)&(L.exp>60)]; print(len(L),round(L.sz.sum()/1e9,2),flush=True); O=[]
    with get_context('spawn').Pool(int(sys.argv[6]),maxtasksperchild=40) as p:
        for q in p.imap_unordered(odin,[r._asdict() for r in L[['p','k','sz','ra','dec']].itertuples(index=False)]): O+=q
    pickle.dump(O,open(sys.argv[5],'wb')); print('KONEC',len(O),flush=True)
