# N352 ostro352.py : ровная цепочка слабых рентгеновских щелчков острее микросекунды, архив NICER (event_cl + orb)
# python3 ostro352.py <nicer20.csv.xz> <папка> <процессов> <от> <шаг> [кадры: nebo,pribor,zerkalo]     правила: prereg.md, записан до счёта 2.01.2027
# python3 ostro352.py podsadki <nicer20.csv.xz> <папка> <процессов> <сколько наблюдений>             подсадки в настоящие записи
import os; os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('NUMBA_NUM_THREADS','1')
import sys,time,json,zlib,re,numpy as np,pandas as pd,requests
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.special import gammaln
C=299792.458; U='https://nasa-heasarc.s3.amazonaws.com/'; H={'User-Agent':'python-requests (citizen astronomy research)'}
NW=80; WMAX=100.; PMIN=.05; PMAX=25.; TOL=1e-6; NOKT=9; KMAX=9; OKON=3e6   # фотонов в окне, с, период от и до, допуск, октав, столбцов ожидания, окон во всём архиве (для записи)
T_={'D':'>f8','E':'>f4','J':'>i4','I':'>i2','K':'>i8','B':'u1','L':'u1','X':'u1','A':'S1'}; S=None
def get(k):
    global S
    if S is None: S=requests.Session(); S.headers.update(H)
    for p in range(5):
        try:
            r=S.get(U+k,timeout=180)
            if r.status_code==200: return r.content
            if r.status_code==404: return None
        except Exception: pass
        time.sleep(1+3*p)
    return None
def tablicy(b):
    b=zlib.decompress(b,31) if b[:2]==b'\x1f\x8b' else b; p=0;O=[]
    while p+2880<=len(b):
        h={};q=p;konec=False
        while not konec:
            blk=b[q:q+2880]
            if len(blk)<2880: return O
            for i in range(0,2880,80):
                c=blk[i:i+80]
                if c[:8]==b'END     ': konec=True;break
                if c[8:10]==b'= ':
                    v=c[10:].decode('ascii','ignore'); v=v[:v.index("'",v.index("'")+1)+1] if v.lstrip().startswith("'") else v.split('/')[0]
                    h[c[:8].decode('ascii','ignore').strip()]=v.strip().strip("'").strip()
            q+=2880
        nx=int(h.get('NAXIS',0)); sz=0
        if nx:
            sz=abs(int(h['BITPIX']))//8
            for k in range(nx): sz*=int(h['NAXIS%d'%(k+1)])
            sz+=int(h.get('PCOUNT',0) or 0)
        if h.get('XTENSION','').startswith('BINTABLE'):
            f=[]
            for k in range(1,int(h['TFIELDS'])+1):
                m=re.match(r'(\d*)([A-Z])',h['TFORM%d'%k]); r=int(m.group(1) or 1); t=m.group(2); n=h.get('TTYPE%d'%k,'c%d'%k)
                if t=='X': r=(r+7)//8
                if t=='A': f.append((n,'S%d'%r)); continue
                f.append((n,T_[t]) if r==1 else (n,T_[t],(r,)))
            dt=np.dtype(f); nr=int(h['NAXIS2']); O.append((h.get('EXTNAME',''),h,np.frombuffer(b,dt,nr,q)))
        p=q+(sz+2879)//2880*2880
    return O
def chitat(r):
    """-> время фотонов (с, шкала NICER, с TIMEZERO), поправка на место станции (с), канал, модуль; None, если файла нет"""
    b=get(f"nicer/data/obs/{r['mes']}/{r['ob']}/xti/event_cl/ni{r['ob']}_0mpu7_cl.evt.gz")
    if b is None: return None,'net sobytij'
    T=tablicy(b); e=[x for x in T if x[0]=='EVENTS'][0]; a=e[2]
    if len(a)<30: return None,'malo'
    t=a['TIME'].astype('f8')+float(e[1].get('TIMEZERO',0) or 0); pi=a['PI'].astype(int); d=a['DET_ID'].astype(int); k=(pi>=30)&(pi<=800); t,pi,d=t[k],pi[k],d[k]; i=np.argsort(t,kind='stable'); t,pi,d=t[i],pi[i],d[i]
    if len(t)<30: return None,'malo'
    k=np.r_[True,np.diff(t)>5e-6]; t,pi,d=t[k],pi[k],d[k]   # группы короче 5 мкс (сбой или ливень) считаются одним событием
    o=get(f"nicer/data/obs/{r['mes']}/{r['ob']}/auxil/ni{r['ob']}.orb.gz")
    if o is None: return None,'net orbity'
    o=[x for x in tablicy(o) if 'TIME' in (x[2].dtype.names or ())][0]; q=o[2]; to=q['TIME'].astype('f8')+float(o[1].get('TIMEZERO',0) or 0); X=np.stack([q['X'],q['Y'],q['Z']],1).astype('f8') if 'X' in q.dtype.names else q['POSITION'].astype('f8')
    if np.median(np.linalg.norm(X,axis=1))>1e6: X=X/1000.
    u,i=np.unique(to,return_index=True); A,D=np.radians([float(r['ra']),float(r['dec'])]); n=np.array([np.cos(D)*np.cos(A),np.cos(D)*np.sin(A),np.sin(D)]); k=(t>u[0])&(t<u[-1]); t,pi,d=t[k],pi[k],d[k]
    if len(t)<30: return None,'orbita ne nakryla'
    return dict(t=t,c=CubicSpline(u,(X[i]@n)/C)(t),pi=pi,d=d,shag=float(np.median(np.diff(u)))),'ok'
@njit(fastmath=True,cache=True)
def okno(x,nmin,ROW,OZH,NH):
    """x: времена фотонов окна от начала, с. nmin[o]: сколько фотонов на гребёнке записывать в октаве o. ROW: (сколько, P, i, j, m). Возвращает число записанных"""
    n=len(x); W=x[n-1]-x[0]; c=0; mx=ROW.shape[0]
    for i in range(n-1):
        for j in range(i+1,n):
            D=x[j]-x[i]
            if D<.5*W: continue
            m0=max(3,int(np.ceil(D/PMAX))); m1=int(D/PMIN)
            for m in range(m0,m1+1):
                f=m/D; tf=TOL*f; s=0; a=x[i]
                for k in range(n):
                    p=(x[k]-a)*f; p=abs(p-np.rint(p)); s+=(p<tf)
                P=1./f; o=min(int(np.log2(P/PMIN)),NOKT-1); lam=(n-2)*2*tf; NH[o]+=1; z=lam*lam/2
                for q in range(3,KMAX): z*=lam/q; OZH[o,q]+=z
                if s>=nmin[o] and c<mx: ROW[c,0]=s; ROW[c,1]=P; ROW[c,2]=i; ROW[c,3]=j; ROW[c,4]=m; c+=1
    return c
def porogi(n,W):
    """с какого числа фотонов записывать: ожидание такого числа во всём архиве меньше 100"""
    o=np.arange(NOKT); P=PMIN*2.**(o+.5); N=n*n/8*np.maximum(.75*W/P*.7,1)*OKON; lam=(n-2)*2*TOL/P; r=[]
    for l,q in zip(lam,N):
        k=1; z=l
        while z*q>100 and k<20: k+=1; z*=l/k
        r.append(k+2)
    return np.array(r,np.int64)
def iskat(x,NH,OZH):
    """все окна одной записи: [(номер первого фотона, n, W, сколько, P, номера фотонов гребёнки)]"""
    R=[]; a=0; N=len(x); ROW=np.zeros((400,5)); w=0
    while a<N-12:
        b=min(a+NW,int(np.searchsorted(x,x[a]+WMAX))); n=b-a
        if n<12 or x[b-1]-x[a]<.5: a+=max(n//2,1); continue
        y=x[a:b]-x[a]; W=y[-1]; c=okno(y,porogi(n,W),ROW,OZH,NH); w+=1
        if c:
            z=ROW[:c]; k_=z[:,0]-2; z=z[np.argsort(k_*np.log((n-2)*2*TOL/z[:,1])-gammaln(k_+1)+np.log(1+n*n/8*.53*W/z[:,1]))]; vz=[]   # сначала самые неслучайные: при равном числе фотонов больший период
            for q in z:
                i,P=int(q[2]),q[1]; p=(y-y[i])/P; k=np.flatnonzero(abs(p-np.rint(p))<TOL/P); s=set(k.tolist())
                if any(len(s&v)>=min(len(s),len(v))-1 for v in vz): continue   # та же гребёнка или её кратная
                vz.append(s); R.append((a,n,round(float(W),3),int(q[0]),float(P),[int(a+v) for v in k]))
                if len(vz)>=5: break
        a+=max(n//2,1)
    return R,w
KADR={'nebo':1.,'pribor':0.,'zerkalo':-1.}
def odin(a):
    r,kadry=a; t0=time.time(); q=dict(ob=r['ob'],obj=r['obj'])
    try:
        d,s=chitat(r)
        if d is None: return dict(q,er=s)
        q.update(n=len(d['t']),T=float(d['t'][-1]-d['t'][0]),shag=d['shag'])
        for f in kadry:
            NH=np.zeros(NOKT); OZH=np.zeros((NOKT,KMAX)); x=d['t']-d['t'][0]+KADR[f]*(d['c']-d['c'][0]); i=np.argsort(x,kind='stable') if (np.diff(x)<0).any() else slice(None); R,w=iskat(x[i],NH,OZH)
            q[f]=dict(w=w,NH=NH.tolist(),OZ=[[float('%.3g'%v) for v in u] for u in OZH],R=[dict(t0=float(d['t'][i][z[0]]),n=z[1],W=z[2],s=z[3],P=z[4],x=[round(float(d['t'][i][k]-d['t'][i][z[0]]),7) for k in z[5]],c=[round(float(d['c'][i][k]),8) for k in z[5]],d=[int(d['d'][i][k]) for k in z[5]],pi=[int(d['pi'][i][k]) for k in z[5]]) for z in R])
        q['s']=round(time.time()-t0,1); return q
    except Exception as e: return dict(q,er=repr(e)[:150])
def podsadka(a):
    """в настоящую запись добавить цепочку: p фотонов на щелчок в среднем, период P, острота 0,3 мкс, ускорение g (м/с2); найдена ли в кадре неба"""
    r,ss=a; g=np.random.default_rng(ss); O=[]
    try:
        d,s=chitat(r)
        if d is None: return O
        t=d['t']-d['t'][0]; c=d['c']-d['c'][0]; x0=t+c; L=min(600.,t[-1]); k=t<L; x0=x0[k]
        if len(x0)<60: return O
        rate=len(x0)/max(1e-3,sum(v for v in np.diff(x0) if v<30))
        for _ in range(6):
            P=10**g.uniform(np.log10(.06),np.log10(20)); rs=10**g.uniform(-1.5,.3)*min(1.,rate); uk=g.choice([0.,0.,.006,.03]); N=int(L/P); mu=rs*P; ch=g.poisson(mu,N+1); e=np.repeat(np.arange(N+1),ch)*P+g.uniform(0,P); e=e+g.normal(0,.3e-6,len(e))+.5*uk/(C*1e3)*(e-L/2)**2
            # фотоны цепочки только туда, где телескоп писал
            j=np.searchsorted(x0,e); z=(j>0)&(j<len(x0)); e=e[z]; j=j[z]; e=e[(x0[j]-x0[j-1])<20]; x=np.sort(np.r_[x0,e]); NH=np.zeros(NOKT); OZH=np.zeros((NOKT,KMAX)); R,w=iskat(x,NH,OZH); ok=0; lu=0
            for q in R:
                f=q[4]/P; h=min(abs(f*m-round(f*m))/(f*m) for m in (1,2,3,4) if round(f*m)>0) if f>.2 else 1
                if h<3e-7: ok=1; lu=max(lu,q[3])
            O.append(dict(ob=r['ob'],rate=round(rate,2),P=P,rs=rs,mu=mu,uk=uk,ns=len(e),T=float(L),na80=rs*min(WMAX,NW/(rate+rs)),ok=ok,lu=lu,zap=len(R)))
    except Exception as ex: O.append(dict(ob=r['ob'],er=repr(ex)[:100]))
    return O
if __name__=='__main__':
    from multiprocessing import Pool
    if sys.argv[1]=='podsadki':
        V=pd.read_csv(sys.argv[2],dtype={'ob':str,'mes':str}); O=sys.argv[3]; os.makedirs(O,exist_ok=True); V=V[(V.exp>300)&(V.exp<20000)&(V.r>.3)].sample(int(sys.argv[5]),random_state=5); L=[(r,i) for i,r in enumerate(V.to_dict('records'))]; A=[]
        with Pool(int(sys.argv[4])) as p:
            for n,q in enumerate(p.imap_unordered(podsadka,L),1):
                A+=q
                if n%20==0: pd.DataFrame(A).to_csv(O+'/podsadki.csv',index=False); print(time.strftime('%H:%M:%S'),n,len(L),len(A),sum(v.get('ok',0) for v in A),flush=True)
        pd.DataFrame(A).to_csv(O+'/podsadki.csv',index=False); print('KONEC',flush=True); sys.exit()
    V=pd.read_csv(sys.argv[1],dtype={'ob':str,'mes':str}); O=sys.argv[2]; PR,a,sh=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); kad=sys.argv[6].split(',') if len(sys.argv)>6 else ['nebo']; os.makedirs(O,exist_ok=True)
    V=V.sample(frac=1,random_state=1).reset_index(drop=True).iloc[a::sh]; f=f'{O}/o{a}_{sh}_{"".join(k[0] for k in kad)}.jsonl'; got={json.loads(l)['ob'] for l in open(f)} if os.path.exists(f) else set(); L=[(r,kad) for r in V.to_dict('records') if r['ob'] not in got]; print('ostalos',len(L),flush=True); t0=time.time(); F=open(f,'a'); nr=0; eks=0
    with Pool(PR) as p:
        for n,q in enumerate(p.imap_unordered(odin,L,chunksize=2),1):
            F.write(json.dumps(q)+'\n'); nr+=sum(len(q[k]['R']) for k in kad if k in q); eks+=q.get('T',0)
            if n%100==0: F.flush(); print(time.strftime('%H:%M:%S'),n,'iz',len(L),'zapisej',nr,'ost min %.0f'%((time.time()-t0)/60/n*(len(L)-n)),flush=True)
    F.flush(); print('KONEC',flush=True)
