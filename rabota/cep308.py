# N308 cep': python3 cep308.py <spisok.parquet: kl,ord,uz,ra,dec,url> <vyhod> <processov> <dolya k/n> <soedinenij>
import os,sys,json,time,hashlib,numpy as np,pandas as pd; os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import luch
from multiprocessing import get_context
def nach(s): luch.SEM=s
VY=sys.argv[2]; POT=int(sys.argv[5]) if len(sys.argv)>5 else 8
def fals(kl):
    h=int(hashlib.md5(('308'+kl).encode()).hexdigest(),16)
    if h%100>=4: return None
    def pod(A,H,nt):
        """podmeshivaet v syrye XX, YY: do vseh stadij"""
        r=np.random.default_rng(h%2**32); f,m=luch.maska(H); ch=np.flatnonzero(m); df=abs(H['foff'])*1e3; ts=H['tsamp']; O=[]
        for _ in range(4):
            j=int(r.integers(len(A))); w=int(r.choice([1,4,16,64,256])); d=float(r.choice([3.6,14.4,57.6,120.,300.])); n=min(nt,max(1,int(round(d/ts)))); t0=int(r.integers(0,nt-n+1)); c=int(r.choice(ch)); c0=max(0,c-w//2); am=float(10**r.uniform(-3.3,-.7)); th=r.uniform(0,np.pi); px=float(r.choice([.5,np.cos(th)**2]))
            for q,p in ((0,px),(1,1-px)):
                a=A[j][q]; b=np.median(a[:,max(0,c0-300):c0+w+300],0); b=np.median(b); a[t0:t0+n,c0:c0+w]+=np.float32(am*2*p*b)
            O.append(dict(luch=j,f=round(float(f[min(c0+w//2,luch.NC-1)]),5),kGc=round(w*df,2),t0=round(t0*ts,1),dt=round(n*ts,1),am=round(am,5),px=round(px,2)))
        return O
    return pod
def odin(a):
    kl,L=a; t0=time.time()
    try:
        r=luch.tochka(L,pot=POT,podlog=fals(kl),vern=True); ev,inf=r[0],r[1]
        if ev is not None: np.save(f'{VY}/S/{kl}.npy',np.clip(np.round(r[2][0]*20000),-32000,32000).astype(np.int16))
        return dict(kl=kl,ev=ev,inf=inf,t=round(time.time()-t0,1))
    except Exception as e: return dict(kl=kl,ev=None,inf=dict(osh=repr(e)[:200]),t=round(time.time()-t0,1))
if __name__=='__main__':
    os.makedirs(VY+'/S',exist_ok=True); fj=VY+'/sob.jsonl'; gt=set()
    if os.path.exists(fj):
        for l in open(fj):
            try: d=json.loads(l); gt.add(d['kl']) if d.get('ev') is not None or d['inf'].get('luchej') is not None else None
            except Exception: pass
    T=pd.read_parquet(sys.argv[1]).sort_values(['ord','kl','uz']); k,n=map(int,sys.argv[4].split('/')); G=[(kl,[(r.uz,float(r.ra),float(r.dec),r.url) for r in g.itertuples()]) for kl,g in T.groupby('kl',sort=False)]; N=len(G); G=[g for i,g in enumerate(G) if i%n==k and g[0] not in gt]; print('edinic',N,'mne',len(G),flush=True); t0=time.time(); ne=0
    cx=get_context('spawn'); sm=cx.Semaphore(int(os.environ.get('NKACH','3')))
    with cx.Pool(int(sys.argv[3]),initializer=nach,initargs=(sm,),maxtasksperchild=25) as p, open(fj,'a') as F:
        for i,o in enumerate(p.imap_unordered(odin,G)):
            F.write(json.dumps(o)+'\n'); F.flush(); ne+=len(o['ev'] or [])
            if i%10==9 or i+1==len(G): print(time.strftime('%H:%M:%S',time.gmtime()),i+1,'iz',len(G),'sobytij',ne,'posl',o['kl'],o['t'],o['inf'].get('kach'),o['inf'].get('nrm'),o['inf'].get('psk'),o['inf'].get('osh',''),'ostalos ch %.1f'%((time.time()-t0)/(i+1)*(len(G)-i-1)/3600),flush=True)
    print('KONEC',flush=True)
