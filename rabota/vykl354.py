# N354 vykl354.py : тишина и полуглубокие провалы у самых ярких источников NICER, поточное чтение cl-файлов с AWS; правила prereg.md
# python3 vykl354.py <список.csv: k,obj,n,exp> <выход.jsonl> <процессов>
import os; os.environ.setdefault('NUMBA_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,re,json,time,requests,numpy as np,pandas as pd,multiprocessing as mp
from numba import njit
try: from isal import isal_zlib as Z
except Exception: import zlib as Z
B='https://nasa-heasarc.s3.amazonaws.com/'; H={'User-Agent':'python-requests (citizen astronomy research)'}
T_={'D':'>f8','E':'>f4','J':'>i4','I':'>i2','K':'>i8','B':'u1','L':'u1'}
def shapka(b,p):
    h={}; q=p
    while True:
        k=b[q:q+2880]
        if len(k)<2880: return None
        for i in range(0,2880,80):
            c=k[i:i+80]
            if c[:8]==b'END     ':
                q+=2880; n=abs(int(h.get('BITPIX',8)))//8 if int(h.get('NAXIS',0)) else 0
                for j in range(int(h.get('NAXIS',0))): n*=int(h['NAXIS%d'%(j+1)])
                n+=int(h.get('PCOUNT',0) or 0) if n else 0; return h,q,n
            if c[8:10]==b'= ':
                v=c[10:].decode('ascii','ignore'); v=v[:v.index("'",v.index("'")+1)+1] if v.lstrip().startswith("'") else v.split('/')[0]; h[c[:8].decode('ascii','ignore').strip()]=v.strip().strip("'").strip()
        q+=2880
def tip(h):
    f=[]
    for k in range(1,int(h['TFIELDS'])+1):
        m=re.match(r'(\d*)([A-Z])',h['TFORM%d'%k]); r=int(m.group(1) or 1); t=m.group(2); n=h.get('TTYPE%d'%k,'c%d'%k)
        if t=='X': f.append((n,'u1',((r+7)//8,))); continue
        if t=='A': f.append((n,'S%d'%r)); continue
        f.append((n,T_[t]) if r==1 else (n,T_[t],(r,)))
    return np.dtype(f)
@njit(cache=True)
def tish(t,a,b,N,lp):
    """паузы: индексы i из [a,b), вероятность (1+g/T)^-(N+1)"""
    R=[]
    for i in range(a,b):
        g=t[i+1]-t[i]; T1=t[i]-t[i-N]
        if g*N<18.*T1: continue
        T=max(T1,t[i+1+N]-t[i+1]); p=-(N+1)*np.log1p(g/max(T,1e-7))
        if p<lp: R.append((i,g,N/max(T,1e-7),p))
    return R
@njit(cache=True)
def proval(t,a,b,w,zmin):
    """полуглубокие: окно w, шаг w/2, соседи +-10 w. -> (время начала, счёт, соседи)"""
    R=[]; x=t[a]; e=t[b-1]; i0=a; i1=a; j0=0; j1=a
    while x<e:
        while i0<b and t[i0]<x: i0+=1
        if i1<i0: i1=i0
        while i1<b and t[i1]<x+w: i1+=1
        while j0<len(t) and t[j0]<x-10*w: j0+=1
        if j1<j0: j1=j0
        while j1<len(t) and t[j1]<x+11*w: j1+=1
        n=i1-i0; s=(j1-j0)-n; mu=s/20.
        if mu>25 and mu-n>zmin*np.sqrt(mu): R.append((x,n,s))
        x+=.5*w
    return R
def bloki(t,d,t0,t1,w):
    m=d//10; f=lambda a,b: np.bincount(np.clip(m[np.searchsorted(t,a):np.searchsorted(t,b)],0,7),minlength=8)[:8].tolist()
    return f(t0-w,t0+1e-9),f(t0+1e-9,t1),f(t1,t1+w)
def odno(a):
    k,obj,nf,exp=a; ob=k.split('/')[-4] if k.count('/')>4 else k; o=dict(ob=re.search(r'ni(\d{10})_',k).group(1),obj=obj); t00=time.time(); N=100
    try:
        r=requests.get(B+k,headers=H,stream=True,timeout=120)
        if r.status_code!=200: return dict(o,er='http %d'%r.status_code)
        D=Z.decompressobj(31) if k.endswith('.gz') else None; buf=bytearray(); faza=0; h=None; ost=0; P=[]; Q=[]; GT=None; tp=np.empty(0); dp=np.empty(0,np.int16); nob=0; by=0; kon=False
        def kusok(x,last=False):
            nonlocal tp,dp,nob
            if len(x):
                t=x['TIME'].astype('f8'); d=x['DET_ID'].astype(np.int16); tp=np.r_[tp,t]; dp=np.r_[dp,d]; nob+=len(t)
            if len(tp)<2*N+50: return
            o_=np.argsort(tp,kind='stable') if (np.diff(tp)<0).any() else None
            if o_ is not None: tp=tp[o_]; dp=dp[o_]
            b=len(tp)-N-2
            if b<=N: return
            for (i,g,rt,p) in tish(tp,N,b,N,-22.):
                if len(P)<4000: P.append(dict(t=float(tp[i]),g=float(g),r=round(float(rt)),p=round(float(p),1),b=bloki(tp,dp,tp[i],tp[i+1],max(.004,3*g)) if p<-27 else None))
            if rt_ok:
                for w in (.001,.002,.005,.01):
                    for (x0,n,s) in proval(tp,N,b,w,7.):
                        if len(Q)<3000: Q.append((w,float(x0),int(n),int(s),bloki(tp,dp,x0,x0+w,4*w)))
            z=len(tp)-2*N-3; z=max(z,0); tp=tp[z:].copy(); dp=dp[z:].copy()
        rt_ok=nf/max(exp,1)>2500
        for c in r.iter_content(4<<20):
            by+=len(c); buf+=D.decompress(c) if D else c
            while True:
                if faza==0:
                    s=shapka(bytes(buf[:400000]),0)
                    if s is None: break
                    h,q,ost=s; pad=(2880-ost%2880)%2880; del buf[:q]; nm=h.get('EXTNAME','')
                    if nm=='EVENTS': dt=tip(h); faza=1; ev=int(h['NAXIS2'])*dt.itemsize
                    else: faza=2
                if faza==1:
                    if len(buf)<min(ev,48<<20): break
                    n=min(len(buf),ev)//dt.itemsize*dt.itemsize; x=np.frombuffer(bytes(buf[:n]),dt); del buf[:n]; ev-=n; kusok(x[['TIME','DET_ID']])
                    if ev==0: faza=3; ost=pad
                    else: continue
                if faza==2:
                    if len(buf)<ost+pad: break
                    if nm.startswith('GTI') and GT is None: gt=np.frombuffer(bytes(buf[:int(h['NAXIS1'])*int(h['NAXIS2'])]),tip(h)); GT=np.stack([gt['START'].astype('f8'),gt['STOP'].astype('f8')],1)
                    del buf[:ost+pad]; faza=0; 
                    if not len(buf): break
                if faza==3:
                    if len(buf)<ost: break
                    del buf[:ost]; faza=0
                    if not len(buf): break
        r.close(); G=GT if GT is not None else np.zeros((0,2)); E=np.sort(G.ravel())
        def vn(t0,t1,m=1.):
            if not len(E): return 0
            j=np.searchsorted(E,t0-m); return int(j==np.searchsorted(E,t1+m) and j%2==1)
        for p in P: p['vn']=vn(p['t'],p['t']+p['g'])
        Q=[q+(vn(q[1],q[1]+q[0]),) for q in Q]; o.update(n=nob,exp=float((G[:,1]-G[:,0]).sum()) if len(G) else exp,GB=round(by/1e9,2),s=round(time.time()-t00),P=P,Q=Q); return o
    except Exception as e: return dict(o,er=repr(e)[:200],GB=0)
if __name__=='__main__':
    L=pd.read_csv(sys.argv[1]); O=sys.argv[2]; got=set()
    if os.path.exists(O): got={json.loads(l)['ob'] for l in open(O) if '"er"' not in l}
    W=[tuple(x) for x in L[['k','obj','n','exp']].itertuples(index=False) if re.search(r'ni(\d{10})_',x.k).group(1) not in got]; t0=time.time(); print(len(L),'ostalos',len(W),flush=True); F=open(O,'a'); gb=0; T=0
    with mp.Pool(int(sys.argv[3])) as p:
        for i,o in enumerate(p.imap_unordered(odno,W),1):
            F.write(json.dumps(o)+'\n'); F.flush(); gb+=o.get('GB',0); T+=o.get('exp',0); P=[x for x in o.get('P',[]) if x['vn'] and x['p']<-27.6]
            if i%10==0 or P: print(time.strftime('%H:%M:%S'),i,len(W),o['ob'],o['obj'][:16],'skorost',round(o.get('n',0)/max(o.get('exp',1),1)),'pauz',len(P),[(round(x['g']*1e3,2),x['r'],x['p']) for x in sorted(P,key=lambda x:x['p'])[:3]],'provalov',sum(q[-1] for q in o.get('Q',[])),o.get('er',''),'GB',round(gb),f'{gb*1e3/max(time.time()-t0,1):.0f} MB/s','ks',round(T/1e3),flush=True)
    print('KONEC',flush=True)
