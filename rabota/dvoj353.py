# N353 dvoj353.py : повторяющийся промежуток между фотонами (разные MPU), архив NICER из кэша №352; правила prereg.md
# python3 dvoj353.py nabl <кэш> <выход.jsonl> <процессов>     каждое наблюдение, 6 мкс .. 1 с
# python3 dvoj353.py celi <кэш> <выход.jsonl> <процессов>     каждая цель целиком, 6 мкс .. 25 с
# python3 dvoj353.py podsadki <кэш> <выход.csv> <сколько>
import os; os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('NUMBA_NUM_THREADS','1')
import sys,glob,json,time,numpy as np,multiprocessing as mp
from numba import njit
from scipy.special import pdtrc
SH=1e-6; D0=6
@njit(cache=True)
def pary(x,m,H,nb):
    n=len(x); j0=0; c=0; mx=nb*1e-6
    for i in range(n):
        k=i+1
        while k<n:
            d=x[k]-x[i]
            if d>=mx: break
            if m[k]!=m[i]:
                b=int(d*1e6+.5)
                if b<nb: H[b]+=1; c+=1
            k+=1
    return c
def piki(H,porog=1e-9,zap=40):
    """острые пики гистограммы: [(шаг, ширина, сколько, ждали, p)]"""
    nb=len(H); h=H.astype(np.int64); S=np.r_[0,np.cumsum(h)]; R=[]; idx=np.arange(nb)
    def summ(a,b): a=np.clip(a,D0,nb); b=np.clip(b,D0,nb); return S[b]-S[a],np.maximum(b-a,1)
    hm=int(h.max()) if nb else 0
    if hm<2: return R
    W=10000
    for w in (0,1,4):
        k_=S[np.clip(idx+w+1,D0,nb)]-S[np.clip(idx-w,D0,nb)]; kand=np.flatnonzero((k_>=3)&(idx>=D0+w)); kand=kand[kand<nb-w-1]
        if not len(kand): continue
        a,na=summ(kand-W,kand+W+1); b1,n1=summ(kand-30,kand-5-w); b2,n2=summ(kand+6+w,kand+31); k=k_[kand]; l1=(a-k)/np.maximum(na-2*w-1,1)*(2*w+1); l2=(b1+b2+.5)/(n1+n2)*(2*w+1)
        # соседний фон берём, только если он сам значим: иначе при редких отсчётах он случайно велик или мал
        l=np.maximum(l1,np.where(b1+b2>=5,l2,0)); p=pdtrc(k-1,np.maximum(l,1e-12)); g=np.flatnonzero(p<porog)
        for q in g[np.argsort(p[g])][:zap]: R.append((int(kand[q]),2*w+1,int(k[q]),float(l[q]),float(p[q])))
    R.sort(key=lambda r:r[4]); O=[]
    for r in R:
        if all(abs(r[0]-o[0])>12 for o in O): O.append(r)
        if len(O)>=zap: break
    return O
def chit(f,popr=True):
    z=np.load(f); x=z['t']+(z['s'].astype(float)+z['e'] if popr else 0); m=(z['d']//10).astype(np.int8); i=np.argsort(x,kind='stable'); return x[i],m[i],str(z['obj']),float(z['ra']),float(z['dec']),float(z['t0']),z['d'][i],z['pi'][i]
def nabl(f):
    try:
        x,m,ob,ra,de,t0,_,_=chit(f); nb=1000000; H=np.zeros(nb,np.uint32); c=pary(x,m,H,nb); return dict(ob=os.path.basename(f)[:-4],obj=ob,n=len(x),par=int(c),P=piki(H))
    except Exception as e: return dict(ob=os.path.basename(f)[:-4],er=repr(e)[:150])
def celi(a):
    nm,F=a
    try:
        nb=25000000; H=np.zeros(nb,np.uint32); n=c=0; T=0.
        for f in F: x,m,ob,ra,de,t0,_,_=chit(f); c+=pary(x,m,H,nb); n+=len(x); d=np.diff(x); T+=float(d[d<30].sum())
        return dict(cel=nm,obj=ob,ra=ra,dec=de,nf=len(F),n=n,T=round(T),par=int(c),P=piki(H))
    except Exception as e: return dict(cel=nm,er=repr(e)[:150])
def spisok(K):
    F=[f for f in sorted(glob.glob(K+'/*.npz')) if not f.endswith('.tmp.npz')]; G={}
    for f in F:
        z=np.load(f); G.setdefault((round(float(z['ra'])/.02),round(float(z['dec'])/.02)),[]).append((f,len(z['d'])))
    return sorted(((f'{k[0]*.02:.2f}_{k[1]*.02:+.2f}',[f for f,_ in v],sum(n for _,n in v)) for k,v in G.items()),key=lambda a:-a[2])
if __name__=='__main__':
    rez,K,O=sys.argv[1:4]; t0=time.time()
    if rez=='podsadki':
        import pandas as pd
        F=[f for f in sorted(glob.glob(K+'/*.npz')) if not f.endswith('.tmp.npz')]; g=np.random.default_rng(3); A=[]
        for f in g.permutation(F)[:int(sys.argv[4])]:
            x,m,ob,*_=chit(f); d=np.diff(x); T=d[d<30].sum(); r=len(x)/max(T,1)
            if T<300: continue
            for _ in range(3):
                D=10**g.uniform(-4.5,-.1); ns=int(g.choice([4,6,8,12,16,25,40])); i=g.integers(0,len(x)-1,ns); u=x[i]+g.uniform(0,.5,ns); y=np.r_[x,u,u+D+g.normal(0,.3e-6,ns)]; mm=np.r_[m,g.integers(0,7,2*ns)]; o=np.argsort(y); H=np.zeros(1000000,np.uint32); pary(y[o],mm[o].astype(np.int8),H,1000000); R=piki(H); ok=[q for q in R if abs(q[0]-D*1e6)<3]; A.append(dict(ob=ob,T=T,r=r,D=D,ns=ns,ok=int(bool(ok)),p=ok[0][4] if ok else 1,lozh=len(R)-len(ok)))
        pd.DataFrame(A).to_csv(O,index=False); d=pd.DataFrame(A); d['rk']=pd.cut(d.r,[0,1,3,10,30]); print(d.groupby(['rk','ns'],observed=True).ok.mean().unstack().round(2).to_string()); print('lozhnyh',d.lozh.sum(),len(d),'%.0f s'%(time.time()-t0)); sys.exit()
    if rez=='nabl': L=[f for f in sorted(glob.glob(K+'/*.npz')) if not f.endswith('.tmp.npz')]; fn=nabl
    else: L=[(a,b) for a,b,_ in spisok(K)]; fn=celi
    got=set()
    if os.path.exists(O): got={(q.get('ob') if rez=='nabl' else q.get('cel')) for q in map(json.loads,open(O))}
    L=[a for a in L if (os.path.basename(a)[:-4] if rez=='nabl' else a[0]) not in got]; print('zadach',len(L),flush=True); F=open(O,'a')
    with mp.Pool(int(sys.argv[4])) as p:
        for n,q in enumerate(p.imap_unordered(fn,L,chunksize=4 if rez=='nabl' else 1),1):
            F.write(json.dumps(q)+'\n')
            if n%(1000 if rez=='nabl' else 100)==0: F.flush(); print(time.strftime('%H:%M:%S'),n,len(L),'%.0f s'%(time.time()-t0),flush=True)
    F.close(); print('KONEC %.0f s'%(time.time()-t0),flush=True)
