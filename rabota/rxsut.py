# N332 rxsut.py <istochnik> <papka> <processov> : vse nablyudeniya RXTE istochnika -> baricentricheskie vremena (s ot REF, TDB s tochnost'yu 2 ms), PHA, PCU
import sys,os,json,time,re,numpy as np,pandas as pd
sys.path.insert(0,'/content/orb'); sys.path.insert(0,'/content/rx'); import rxte as R,nic
from multiprocessing import get_context
def odin(r):
    from scipy.interpolate import CubicSpline
    ob=r['ob']; fn=f"{r['out']}/{ob}.npz"
    if os.path.exists(fn): return ob,'est',0
    try:
        E=[]
        for k in r['keys']:
            b=R.vzyat(k)
            if b is None: continue
            q=R.fajl(b); del b
            if q is None or len(q[0])<200 or q[4]>.0003: continue
            m=re.match(r'E_\d+us_\d+[MB]_(\d+)_',q[5]); E.append((int(m.group(1)) if m else 0,q[4],float(q[0].min()),float(q[0].max()),q))
        if not E: return ob,'net sobytij',0
        E.sort(key=lambda x:x[:3]); V=[]
        for c0,st,a_,b_,q in E:
            if all(min(b_,w[1])-max(a_,w[0])<=30 for w in V): V.append((a_,b_,q))
        V=[w[2] for w in V]; t=np.concatenate([q[0] for q in V]); ph=np.concatenate([q[1] for q in V]); G=np.concatenate([q[3] if len(q[3]) else np.array([[q[0][0],q[0][-1]]]) for q in V]); i=np.argsort(t,kind='stable'); t,ph=t[i],ph[i]
        n=nic.napr(r['ra'],r['dec']); o=R.orbity(r['pap'],ob,t[0],t[-1])
        if o is None: return ob,'net orbity',0
        rI=CubicSpline(o[0],(o[1]@n)/nic.C); a=max(np.searchsorted(R.GZ,t[0])-4,0); e=np.searchsorted(R.GZ,t[-1])+4; rE=CubicSpline(R.GZ[a:e],(R.ZZ[a:e]@n)/nic.C); G=G[np.argsort(G[:,0])]
        zh=np.zeros(len(t),bool)
        for g0,g1 in G: i0,i1=np.searchsorted(t,[max(g0,o[0][0]),min(g1,o[0][-1])]); zh[i0:i1]=True
        t,ph=t[zh],ph[zh]
        if len(t)<200: return ob,'malo',0
        w=np.arange(t[0]-1,t[-1]+2,1.); w=np.clip(w,o[0][0],o[0][-1]); c=rI(w)+rE(w); tb=t+np.interp(t,w,c)
        np.savez(fn,t=tb,p=ph.astype(np.int16),g=np.array([[g0+np.interp(g0,w,c),g1+np.interp(g1,w,c)] for g0,g1 in G])); return ob,'ok',len(tb)
    except Exception as ex: return ob,repr(ex)[:200],0
if __name__=='__main__':
    im,out,P=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.makedirs(out,exist_ok=True); L=pd.read_parquet('/content/rx/rx_spisok.parquet'); L=L[L.im==im].sort_values('met'); dl=[dict(ob=r.ob,pap=r.pap,keys=list(r.keys_),ra=r.ra,dec=r.dec,out=out) for r in L.rename(columns={'keys':'keys_'}).itertuples()]; cx=get_context('spawn'); sm=cx.Semaphore(3); t0=time.time(); n=0; s={}
    with cx.Pool(P,initializer=R.nach,initargs=(sm,),maxtasksperchild=40) as p:
        for ob,st,k in p.imap_unordered(odin,dl):
            n+=1; s[st]=s.get(st,0)+1
            if n%50==0 or n==len(dl): print(time.strftime('%H:%M:%S'),im,n,'iz',len(dl),{k:v for k,v in list(s.items())[:6]},round(time.time()-t0),flush=True)
    print('KONEC',im,flush=True)
