
import numpy as np, json, sys, os, time
sys.path.insert(0,'/content/bl'); import shir293 as sh
from concurrent.futures import ThreadPoolExecutor
def signal(rng,T,vid,w):
    # kartinka moshchnosti [T,shir]: vid A postoyannyj s modulyaciej, B posylki sekundnye, C svist (drejf), D reshyotka
    if vid=='A': s=np.ones((T,w))*rng.gamma(4,.25,(T,w))
    elif vid=='B':
        p=int(rng.integers(2,40)); d=max(1,int(p*rng.uniform(.1,.5))); s=np.zeros((T,w)); s[(np.arange(T)+rng.integers(p))%p<d]=1
    elif vid=='C':
        L=int(w*8); s=np.zeros((T,L)); k=rng.uniform(.2,1)*(L-w)/T*(1 if rng.random()<.5 else -1); a=0 if k>0 else L-w
        for t in range(T): i=int(a+k*t); s[t,max(0,i):i+w]=1
    else:
        L=w*16; s=np.zeros((T,L)); 
        for j in range(8): s[:,j*2*w:j*2*w+w]=1
    return s.astype(np.float32)
def proba(c,rng,n=24,on=(0,2,4)):
    with ThreadPoolExecutor(3) as ex: b=list(ex.map(sh.kachat,c['url']))
    if any(x is None for x in b): return []
    R=[sh.chitat(x) for x in b]; T=min(r[0].shape[0] for r in R); Xs=[r[0][:T] for r in R]; at=R[0][1]; N=Xs[0].shape[1]; nb=N//1024
    Ev0,_,_=sh.seans(Xs,at); zan=np.array([e['f'] for e in Ev0]); O=[]; mest=rng.permutation(np.arange(4,nb-4))[::1]; pol=[]
    for b0 in mest:
        if len(O)>=n: break
        f=at['fch1']+at['foff']*(b0*1024+512)
        if len(zan) and np.min(np.abs(zan-f))<3: continue
        if any(abs(b0-x)<4 for x in pol): continue
        pol.append(b0); vid=str(rng.choice(list('AABBCD'))); w=int(2**rng.integers(0,8 if vid in 'AB' else 5)); A=float(10**rng.uniform(-3,0)) ; s=signal(rng,T,vid,w); L=s.shape[1]; i0=int(b0*1024+rng.integers(60,1024-60-min(L,800))) if L<800 else int(b0*1024+60)
        for k in on:
            i1=min(N,i0+L); lv=np.median(Xs[k][:,b0*1024+60:b0*1024+900]); Xs[k][:,i0:i1]+=A*lv*s[:,:i1-i0]*(rng.exponential(1.,(T,i1-i0)).astype(np.float32)*.0+1)
        O.append(dict(vid=vid,w=w,A=A,L=L,f0=at['fch1']+at['foff']*i0,f1=at['fch1']+at['foff']*(i0+L)))
    Ev,_,_=sh.seans(Xs,at); m=1 if on[0]==0 else -1
    for o in O:
        lo,hi=min(o['f0'],o['f1'])-.01,max(o['f0'],o['f1'])+.01; q=[e for e in Ev if e['m']==m and e['t'] in 'AB' and e['f']+e['w']*.00286/2>=lo and e['f']-e['w']*.00286/2<=hi]; o['nash']=len(q)>0; o['z']=max([e['z'] for e in q],default=0); o['tip']=''.join(sorted({e['t'] for e in q})); o['id']=c['id']
    return O
if __name__=='__main__':
    C=json.load(open(sys.argv[1])); n=int(sys.argv[2]); rng=np.random.default_rng(2930); F=open(sys.argv[3],'a')
    for c in [C[i] for i in rng.choice(len(C),n,replace=False)]:
        try:
            for o in proba(c,rng): F.write(json.dumps(o)+'\n')
            F.flush(); print(time.strftime('%H:%M:%S'),c['cel'],flush=True)
        except Exception as e: print('ERR',repr(e)[:200],flush=True)
    print('KONEC',flush=True)
