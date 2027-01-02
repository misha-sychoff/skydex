# №358: один проход по таблице detection PS1 DR2 (HATS, AWS). Запуск: python3 -u skan358.py <spisok.json> <papka> <processov>
# Для каждой части: чтение шести столбцов, разбор объектов (numba), события: 1 = вспышка в известном объекте, 2 = новый объект (до 300 суток), 3 = тень, 4 = долгий новый объект (300-800 суток).
import sys,os,json,time,numpy as np,pyarrow.parquet as pq,pyarrow.fs as pafs,numba as nb,pickle,lzma
from concurrent.futures import ProcessPoolExecutor,as_completed
K=['objID','obsTime','filterID','psfFlux','kronFlux','psfQfPerfect','infoFlag']
B='stpubdata/panstarrs/ps1/public/hats/detection/detection/dataset'
BRAK=0x80|0x800|0x1000|0x2000|0x20000000|0x40000000|0x80000000   # насыщение, дефект, насыщено, косм. луч, луч звезды, призрак, вне матрицы
LIM=np.array([5.75,6.92,9.12,15.8,47.9])                        # предел 5 сигм одиночного снимка, мкЯн, grizy
def pos(o):
    o=np.asarray(o,np.int64); z=o//10**13; ra=(o//10**4)%10**9/1e6; de=(z+(o%10**4)/1e4)*(1/120.)-90.; return ra,de

@nb.njit(cache=True)
def med(a,n):
    if n==0: return np.nan
    b=np.sort(a[:n]); return b[n//2] if n%2 else .5*(b[n//2-1]+b[n//2])

@nb.njit(cache=True)
def razbor(obj,t,f,P,Kr,ok,LIM,out,mx):
    """строки отсортированы по objID. out: [nachalo, konec, vid, t0, t1, n_noch, dP/F, dP мкЯн, sig, kron/psf, F_ur, n_vne]"""
    N=len(obj); k=0; i=0
    nt=np.zeros(400); nf=np.zeros(400,np.int64); nP=np.zeros(400); nK=np.zeros(400); nn=np.zeros(400,np.int64); ns=np.zeros(400,np.int64)
    a=np.zeros(400); b=np.zeros(400); da=np.zeros(400); db=np.zeros(400); mP=np.zeros(5); mK=np.zeros(5); sP=np.zeros(5); sK=np.zeros(5); cn=np.zeros(5,np.int64)
    while i<N:
        j=i+1
        while j<N and obj[j]==obj[i]: j+=1
        n=j-i
        if n<3 or n>1500: i=j; continue
        # хорошие замеры -> ночи
        m=0; ng=0
        idx=np.argsort(t[i:j])
        for q in idx:
            r=i+q
            if not ok[r]: continue
            ng+=1; d=np.floor(t[r]-.1); hit=-1
            for u in range(max(0,m-5),m):
                if nf[u]==f[r] and np.floor(nt[u]/max(nn[u],1)-.1)==d: hit=u
            if hit>=0: nt[hit]+=t[r]; nP[hit]+=P[r]; nK[hit]+=Kr[r]; nn[hit]+=1
            elif m<400: nt[m]=t[r]; nf[m]=f[r]; nP[m]=P[r]; nK[m]=Kr[r]; nn[m]=1; m+=1
        if ng<3 or m<2: i=j; continue
        for u in range(m): nt[u]/=nn[u]; nP[u]/=nn[u]; nK[u]/=nn[u]
        # сезоны
        s=0; ns[0]=0
        for u in range(1,m):
            if nt[u]-nt[u-1]>90: s+=1
            ns[u]=s
        # сколько разных суток
        nd=1
        for u in range(1,m):
            if nt[u]-nt[u-1]>.5: nd+=1
        dl=nt[m-1]-nt[0]
        if dl<=300:
            # вид 2: новый объект (соседей проверяем потом)
            if nd>=2:
                g=0; fr=0.
                for u in range(m): a[u]=nP[u]/LIM[nf[u]]
                fr=med(a,m)
                if fr>=2. and k<mx: out[k]=np.array([i,j,2,nt[0],nt[m-1],nd,0.,0.,fr,0.,0.,0.]); k+=1
            i=j; continue
        if dl<=800 and ng>=6 and nd>=4:
            # вид 4: долгий новый объект (300-800 суток)
            for u in range(m): a[u]=nP[u]/LIM[nf[u]]
            fr=med(a,m)
            if fr>=3. and k<mx: out[k]=np.array([i,j,4,nt[0],nt[m-1],nd,0.,0.,fr,0.,0.,0.]); k+=1
        if m<5: i=j; continue
        # быстрый отсев постоянных объектов до перебора окон
        est=False
        for c in range(5):
            q=0
            for u in range(m):
                if nf[u]==c: a[q]=nP[u]; q+=1
            if q<2: continue
            M0=med(a,q); lo=1e30
            for u in range(q): lo=min(lo,a[u])
            for u in range(m):
                if nf[u]!=c: continue
                e0=LIM[c]/5/np.sqrt(nn[u])
                if nP[u]-lo>.11*lo and nP[u]-lo>4.5*e0: est=True; break
                if M0-nP[u]>.2*M0 and M0-nP[u]>5*e0: est=True; break
            if est: break
        if not est: i=j; continue
        # виды 1 и 3: окно = один или два соседних сезона не длиннее 400 суток
        best=0.; bo=np.zeros(12); bt=0.; bq=np.zeros(12)
        for s0 in range(s+1):
            for w in range(2):
                s1=s0+w
                if s1>s: continue
                t0=1e9; t1=-1e9
                for u in range(m):
                    if s0<=ns[u]<=s1: t0=min(t0,nt[u]); t1=max(t1,nt[u])
                if t1-t0>400: continue
                # уровень вне окна
                vne=0
                for c in range(5):
                    q=0
                    for u in range(m):
                        if nf[u]==c and not(s0<=ns[u]<=s1): a[q]=nP[u]; b[q]=nK[u]; q+=1
                    cn[c]=q
                    if q==0: continue
                    mP[c]=med(a,q); mK[c]=med(b,q)
                    for u in range(q): da[u]=abs(a[u]-mP[c]); db[u]=abs(b[u]-mK[c])
                    sP[c]=1.4826*med(da,q) if q>=3 else .08*mP[c]; sK[c]=1.4826*med(db,q) if q>=3 else .08*mK[c]
                    if q<5: sP[c]=max(sP[c],.04*mP[c]); sK[c]=max(sK[c],.05*mK[c])
                # прибавки внутри
                np_=0; nm_=0; tp0=1e9; tp1=-1e9; sm=0.; smd=0.; lastn=-9.; lastm=-9.; fmask=0; fpl=0; tm0=1e9; tm1=-1e9; ssm=0.; q1=0; rs=0.; sumF=0.; bestr=0.; bestd=0.
                for u in range(m):
                    if not(s0<=ns[u]<=s1): continue
                    c=nf[u]
                    if cn[c]<2 or mP[c]<=0 or mK[c]<=0: continue
                    eP=np.sqrt(sP[c]**2*(1+1./cn[c])+(.03*nP[u])**2+(LIM[c]/5)**2/nn[u]); eK=np.sqrt(sK[c]**2*(1+1./cn[c])+(.04*nK[u])**2+(LIM[c]/4)**2/nn[u])
                    dP=nP[u]-mP[c]; dK=nK[u]-mK[c]; zP=dP/eP; zK=dK/eK
                    if zP>5 and zK>4 and dP>.12*mP[c] and dK>.10*mK[c] and .5<dK/dP<2.:
                        if nt[u]-lastn>.5: np_+=1; lastn=nt[u]
                        fpl|=(1<<c); tp0=min(tp0,nt[u]); tp1=max(tp1,nt[u]); sm+=min(zP,zK); a[q1]=dK/dP; q1+=1
                        if dP/mP[c]>bestr: bestr=dP/mP[c]; bestd=dP
                    if zP<-6 and zK<-5 and dP<-.25*mP[c] and dK<-.22*mK[c]:
                        if nt[u]-lastm>.5: nm_+=1; lastm=nt[u]
                        fmask|=(1<<c); tm0=min(tm0,nt[u]); tm1=max(tm1,nt[u]); smd+=min(-zP,-zK)
                nv=0; nvp=0; raz=0.; rz2=0.
                for c in range(5):
                    if cn[c]>=2:
                        nv+=cn[c]
                        if fpl&(1<<c): raz=max(raz,sP[c]/max(mP[c],1e-9)); nvp+=cn[c]
                        if fmask&(1<<c): rz2=max(rz2,sP[c]/max(mP[c],1e-9))
                F=0.
                for c in range(5):
                    if cn[c]>0: F=max(F,mP[c])
                if np_>=2 and nvp>=3 and raz<bestr/3. and sm>best:
                    best=sm; bo=np.array([i,j,1,tp0,tp1,np_,bestr,bestd,sm,med(a,q1),F,nv])
                if nm_>=2 and nv>=5 and rz2<.05 and (fmask&(fmask-1))!=0 and smd>bt:
                    bt=smd; bq=np.array([i,j,3,tm0,tm1,nm_,0.,0.,smd,0.,F,nv])
        if best>0 and k<mx: out[k]=bo; k+=1
        elif bt>0 and k<mx: out[k]=bq; k+=1
        i=j
    return k

@nb.njit(cache=True)
def sosedi(obj,t,f,ok,i0,i1,ra0,F,LIM,t0,t1,cosd):
    """сколько ночей в других сезонах снимали место: соседи той же полосы склонения до 100 секунд; возвращает (ночей вне окна в фильтрах с достаточной глубиной, ночей в окне)"""
    N=len(obj); z=obj[i0]//10**13; W=100./3600/cosd; T=np.zeros(600); m=0; M=np.zeros(600); mm=0
    for sg in (-1,1):
        r=i0-1 if sg<0 else i1
        st=0
        while 0<=r<N and st<20000:
            st+=1
            if obj[r]//10**13!=z: break
            ra=((obj[r]//10**4)%10**9)/1e6
            if abs(ra-ra0)>W: break
            if ok[r] and F[f[r]]>0:
                d=np.floor(t[r]-.1)*10+f[r]
                if t[r]<t0-20 or t[r]>t1+20:
                    hit=False
                    for u in range(m):
                        if T[u]==d: hit=True; break
                    if not hit and m<600: T[m]=d; m+=1
            r+=sg
    return m,T[:m]

def odna(a):
    (n,p),pap=a; t0=time.time(); u=f'{B}/Norder={n}/Dir={p//10000*10000}/Npix={p}.parquet'
    fo=f'{pap}/{n}_{p}.pkl'
    if os.path.exists(fo): return n,p,-1,0,0.
    for k in range(4):
        try: fs=pafs.S3FileSystem(anonymous=True,region='us-east-1',connect_timeout=20,request_timeout=60); T=pq.read_table(u,columns=K,filesystem=fs,pre_buffer=True,use_threads=False); break
        except Exception as e:
            er=repr(e)[:120]; time.sleep(3+5*k)
    else: return n,p,-2,0,er
    tch=time.time()-t0
    o=T['objID'].to_numpy(); t=T['obsTime'].to_numpy(); f=(T['filterID'].to_numpy()-1).astype(np.int64); P=np.nan_to_num(T['psfFlux'].to_numpy()*1e6,nan=-1.,posinf=-1.,neginf=-1.); Kr=np.nan_to_num(T['kronFlux'].to_numpy()*1e6,nan=-1.,posinf=-1.,neginf=-1.); q=T['psfQfPerfect'].to_numpy(); fl=T['infoFlag'].to_numpy(); del T
    if len(o)>1 and np.any(o[1:]<o[:-1]): j=np.argsort(o,kind='stable'); o,t,f,P,Kr,q,fl=o[j],t[j],f[j],P[j],Kr[j],q[j],fl[j]
    ok=(q>=.85)&((fl&BRAK)==0)&(P>0)&(Kr>0)&(f>=0)&(f<5)&(t>1000)
    out=np.zeros((400000,12)); k=razbor(o,t,f,P,Kr,ok,LIM,out,len(out)); out=out[:k]; R=[]
    nvse=int((np.diff(o)!=0).sum()+1)
    for z in out:
        i0,i1=int(z[0]),int(z[1]); vid=int(z[2]); ra,de=pos(o[i0]); w=ok[i0:i1]
        if vid==1 and not(1.26<z[10] and z[10]+z[7]>14.5 and z[10]<5750): continue   # ярче 21 (вместе с прибавкой), слабее 14,5
        if vid==3 and not(20<z[10]<5750): continue
        if vid in (2,4):
            F=np.zeros(5)
            for c in range(5):
                v=P[i0:i1][w&(f[i0:i1]==c)]
                if len(v): F[c]=np.median(v)
            F[F<1.6*LIM]=0
            if not (F>0).any(): continue
            m,_=sosedi(o,t,f,ok,i0,i1,float(ra),F,LIM,z[3],z[4],max(np.cos(np.radians(de)),.05))
            if m<(2 if vid==2 else 3): continue
            z=z.copy(); z[11]=m; z[10]=F.max()
        R.append((int(o[i0]),z[2:].astype(np.float32),t[i0:i1].astype(np.float64),f[i0:i1].astype(np.int8),P[i0:i1].astype(np.float32),Kr[i0:i1].astype(np.float32),w,(q[i0:i1]*100).clip(0,255).astype(np.uint8)))
    # соседи ближе 6 секунд (для движения и деления звёзд): первая строка каждого объекта
    if R:
        st=np.r_[0,np.nonzero(np.diff(o))[0]+1]; en=np.r_[st[1:],len(o)]; ra,de=pos(o[st]); c=np.cos(np.radians(de.mean())); from scipy.spatial import cKDTree
        X=np.c_[ra*c,de]*3600; Tk=cKDTree(X); r0,d0=pos(np.array([r[0] for r in R])); S=Tk.query_ball_point(np.c_[r0*c,d0]*3600,6.); R2=[]
        for r,s,x0 in zip(R,S,np.c_[r0*c,d0]*3600):
            L=[]
            for v in s:
                if o[st[v]]==r[0]: continue
                w=slice(st[v],en[v]); g=ok[w]
                if g.sum()<2: continue
                L.append((round(float(np.hypot(*(X[v]-x0))),2),int(g.sum()),float(np.median(P[w][g])),float(t[w][g].min()),float(t[w][g].max())))
            R2.append(r+(L,))
        R=R2
    pickle.dump(dict(n=len(o),nob=nvse,R=R),open(fo+'.tmp','wb')); os.rename(fo+'.tmp',fo); return n,p,len(o),len(R),round(tch,1)

if __name__=='__main__':
    L=json.load(open(sys.argv[1])); pap=sys.argv[2]; os.makedirs(pap,exist_ok=True); NP=int(sys.argv[3]); t0=time.time(); ns=0; ne=0; nz=0; c=0
    # прогреть numba один раз
    odn=odna((tuple(L[0]),pap))
    with ProcessPoolExecutor(NP) as ex:
        F={ex.submit(odna,((int(a),int(b)),pap)):(a,b) for a,b in L}
        for f in as_completed(F):
            try: n,p,k,r,tc=f.result()
            except Exception as e: print('PADENIE',F[f],repr(e)[:160],flush=True); nz+=1; continue
            c+=1
            if k==-2: print('ne chitaetsya',n,p,tc,flush=True); nz+=1; continue
            if k>0: ns+=k; ne+=r
            if c%50==0: print(time.strftime('%H:%M:%S',time.gmtime()),c,len(L),'strok %.2f mlrd'%(ns/1e9),'sobytij',ne,'oshibok',nz,'%.1f chast/min'%(c/(time.time()-t0)*60),flush=True)
    print('KONEC',c,ns,ne,nz,flush=True)
