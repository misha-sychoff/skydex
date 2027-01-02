# N352 ostro352c.py : острый ритм, счёт через цепные дроби на видеокарте (правила prereg.md и дополнение 1)
# python3 ostro352c.py kesh <nicer20.csv.xz> <папка кэша> <процессов>                        прочитать архив, времена и поправки -> <ob>.npz
# python3 ostro352c.py schet <папка кэша> <папка> <кадры> <чтецов> [следить 0|1]            счёт; строки jsonl
# python3 ostro352c.py podsadki <папка кэша> <папка> <сколько> <зерно>                      подсадки
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,time,json,glob,numpy as np,pandas as pd,multiprocessing as mp
from scipy.special import gammaln
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import ostro352 as o1
TIK=5e-8; C=o1.C; NOKT=9; VID={'A':(100.,300,.05,25.),'B':(400.,600,.2,100.)}; DOP=(20,60); OKON={'A':1.5e6,'B':1.5e6}
KOD=r'''
extern "C" __global__ void cep(const int* x,const int* w0,const int* wn,const int* pol,const int* iw,const int* ii,const int* nmin,const long long np,const long long a0,int* cnt,int* R,const int mx,const int T,const double tik,const double pmin,const double pmax,const int nokt){
 long long a=a0+(long long)blockIdx.x*blockDim.x+threadIdx.x; if(a>=np) return;
 int w=iw[a],i=ii[a]; const int* X=x+w0[w]; const int n=wn[w]; const int xi=X[i]; const int nm=nmin[w*nokt+nokt-1]; int H[96];
 for(int j=n-1;j>i;j--){ const unsigned D=(unsigned)(X[j]-xi); if((int)D<pol[w]) break; const unsigned qm=(unsigned)(D*tik/pmin); int nh=0;
  for(int l=0;l<n;l++){ if(l==i||l==j) continue; int d=X[l]-xi; while(d<0) d+=D; while((unsigned)d>=D) d-=D; unsigned A=D,b=(unsigned)d,k0=0,k1=1;
   while(true){ if(b<=(unsigned)T*k1){ if(nh<96) H[nh++]=(int)k1; break; } unsigned q=A/b,t=A-q*b; A=b; b=t; t=q*k1+k0; k0=k1; k1=t; if(k1>qm) break; } }
  if(nh+2<nm) continue; int q0=(int)ceil(D*tik/pmax); if(q0<3) q0=3; int bs=0,bm=0;
  for(int h=0;h<nh;h++){ for(int m=H[h];m<=(int)qm;m+=H[h]){ if(m<q0) continue; int s=2; for(int g=0;g<nh;g++) s+=(m%H[g]==0); if(s>=nm&&(s>bs||(s==bs&&m<bm))){ int o=(int)floor(log2(D*tik/m/pmin)); if(o>nokt-1) o=nokt-1; if(o<0) o=0; if(s>=nmin[w*nokt+o]){ bs=s; bm=m; } } } }
  if(bs){ int c=atomicAdd(cnt,1); if(c<mx){ R[c*5]=w; R[c*5+1]=i; R[c*5+2]=j; R[c*5+3]=bm; R[c*5+4]=bs; } }
 } }
'''
def porogi(n,W,pmin,pmax,T,okon):
    o=np.arange(NOKT); P=pmin*2.**(o+.5); N=n*n/8*np.maximum(.75*W/P*.7,1)*okon; lam=(n-2)*2*T*TIK/P; r=[]
    for l,q in zip(lam,N):
        k=1; z=l
        while z*q>100 and k<60: k+=1; z*=l/k
        r.append(k+2)
    return r
def okna(x,Wm,nw):
    L=[]; a=0; N=len(x); W=int(Wm/TIK)
    while a<N-12:
        b=min(a+nw,int(np.searchsorted(x,x[a]+W))); n=b-a
        if n>=12 and x[b-1]-x[a]>1./TIK: L.append((a,b))
        a+=max(n//2,1)
        if b>=N: break
    return L
class Karta:
    def __init__(s):
        import cupy as cp; s.cp=cp; s.f=cp.RawModule(code=KOD).get_function('cep'); s.MX=3000000; s.R=cp.zeros((s.MX,5),cp.int32); s.cnt=cp.zeros(1,cp.int32)
    def schet(s,Q,vid,T,ozh=True):
        cp=s.cp; Wm,nw,pmin,pmax=VID[vid]; wn=np.array([len(q) for q in Q],np.int32); cs=np.cumsum(wn); w0=np.r_[0,cs[:-1]].astype(np.int32); x=np.concatenate(Q).astype(np.int32); W=np.array([q[-1]-q[0] for q in Q]); pol=(W//2).astype(np.int32); nm=np.array([porogi(len(q),w*TIK,pmin,pmax,T,OKON[vid]) for q,w in zip(Q,W)],np.int32)
        ni=np.array([int(np.searchsorted(q,q[-1]-p,side='right')) for q,p in zip(Q,pol)]); cu=np.r_[0,np.cumsum(ni)]; G=[cp.asarray(v) for v in (x,w0,wn,pol)]; tot=int(cu[-1]); id_=cp.arange(tot,dtype=cp.int64); iw=(cp.searchsorted(cp.asarray(cu),id_,side='right')-1).astype(cp.int32); ii=(id_-cp.asarray(cu)[iw]).astype(cp.int32); nmg=cp.asarray(nm.ravel()); s.cnt[...]=0; BL=256; rab=float((ni*(wn/4.)*wn).sum())/max(tot,1); sh=max(1,int(4e9/rab))//BL*BL or BL
        for a in range(0,tot,sh): s.f(((min(sh,tot-a)+BL-1)//BL,),(BL,),(*G,iw,ii,nmg,np.int64(tot),np.int64(a),s.cnt,s.R,np.int32(s.MX),np.int32(T),np.float64(TIK),np.float64(pmin),np.float64(pmax),np.int32(NOKT)))
        c=int(s.cnt[0]); R=cp.asnumpy(s.R[:min(c,s.MX)]); OZ=np.zeros((NOKT,16)); NH=np.zeros(NOKT)
        if ozh:   # ожидание по Пуассону: сумма по парам (по 24 долям длины пары) и по m
            for dl in (np.arange(24)+.5)/48+.5:
                D=W*TIK*dl; np_=wn*(wn-1.)*(1-dl)/24*.5*2; lam1=2*T*TIK*(wn-2)/D   # число пар с такой длиной для равномерных времён: n(n-1)(1-dl)*d(dl), d(dl)=1/48
                np_=wn*(wn-1.)*(1-dl)/48
                for o in range(NOKT):
                    lo=np.maximum(np.maximum(np.floor(D/(pmin*2.**(o+1)))+1,np.ceil(D/pmax)),3) if o<NOKT-1 else np.maximum(np.ceil(D/pmax),3); hi=np.floor(D/(pmin*2.**o)); k_=hi>=lo; a_,b_=lo[k_]-.5,hi[k_]+.5; NH[o]+=float((np_[k_]*(b_-a_)).sum())
                    for k in range(1,16): OZ[o,k]+=float((np_[k_]*lam1[k_]**k*(b_**(k+1)-a_**(k+1))).sum())/(k+1)/np.exp(gammaln(k+1))
        return R,c,OZ,NH
def otbor(R,Q,T,skolko=5):
    O=[]
    if not len(R): return O
    for w,d in pd.DataFrame(R,columns=['w','i','j','m','s']).groupby('w'):
        x=Q[w]*TIK; n=len(x); W=x[-1]; P=(x[d.j.values]-x[d.i.values])/d.m.values; k=d.s.values-2; L=k*np.log((n-2)*2*T*TIK/P)-gammaln(k+1)+np.log(1+n*n/8*.53*W/P); vz=[]
        for q in np.argsort(L,kind='stable')[:2000]:
            i,p=int(d.i.values[q]),P[q]; u=(x-x[i])/p; kk=np.flatnonzero(abs(u-np.rint(u))<=(T+.5)*TIK/p); s=set(kk.tolist())
            if any(len(s&v)>=min(len(s),len(v))-1 for v in vz): continue
            vz.append(s); O.append((w,len(kk),float(p),kk,float(L[q])))
            if len(vz)>=skolko: break
    return O
def zemlya():
    f='/content/ostr/zem.npz'
    if not os.path.exists(f):
        from astropy.time import Time; from astropy.coordinates import get_body_barycentric
        g=np.arange(9.0e7,4.2e8,7200.); t=Time(56658+0.000777592592592593+g/86400.,format='mjd',scale='tt'); np.savez(f,g=g,z=get_body_barycentric('earth',t).xyz.to_value('km').T)
    z=np.load(f); return z['g'],z['z']
GZ=None
def kesh1(a):
    global GZ
    r,O=a; f=f"{O}/{r['ob']}.npz"
    if os.path.exists(f): return r['ob'],'est',0
    try:
        from scipy.interpolate import CubicSpline
        if GZ is None: GZ=zemlya()
        d,s=o1.chitat(r)
        if d is None: open(f"{O}/{r['ob']}.net",'w').write(s); return r['ob'],s,0
        A,D=np.radians([float(r['ra']),float(r['dec'])]); n=np.array([np.cos(D)*np.cos(A),np.cos(D)*np.sin(A),np.sin(D)]); t=d['t']; i,j=max(np.searchsorted(GZ[0],t[0])-4,0),np.searchsorted(GZ[0],t[-1])+4; e=CubicSpline(GZ[0][i:j],GZ[1][i:j]@n/C)(t)
        np.savez(f+'.tmp.npz',t0=t[0],t=t-t[0],s=(d['c']-d['c'][0]).astype(np.float32),e=e-e[0],e0=e[0]+d['c'][0],d=d['d'].astype(np.int8),pi=d['pi'].astype(np.int16),shag=d['shag'],obj=str(r['obj']),ra=float(r['ra']),dec=float(r['dec'])); os.replace(f+'.tmp.npz',f); return r['ob'],'ok',len(t)
    except Exception as ex: return r['ob'],repr(ex)[:120],0
def vrem(z,k):
    return z['t']+(0 if k=='pribor' else (1. if k=='nebo' else -1.)*z['s'].astype(float)+z['e'])
def chit(a):
    f,kad=a
    try:
        z=dict(np.load(f)); q=dict(ob=os.path.basename(f)[:-4],obj=str(z['obj']),n=len(z['t']),T=float(z['t'][-1]),t0=float(z['t0']),t=z['t'],d=z['d'],pi=z['pi'],k={})
        for k in kad:
            x=np.rint(vrem(z,k)/TIK).astype(np.int64); i=np.argsort(x,kind='stable'); x=x[i]; q['k'][k]=(x,i,{v:okna(x,VID[v][0],VID[v][1]) for v in VID})
        return q
    except Exception as e: return dict(ob=os.path.basename(f)[:-4],er=repr(e)[:150])
if __name__=='__main__':
    rez=sys.argv[1]
    if rez=='kesh':
        V=pd.read_csv(sys.argv[2],dtype={'ob':str,'mes':str}); O=sys.argv[3]; os.makedirs(O,exist_ok=True); zemlya(); V=V.sample(frac=1,random_state=1); L=[(r,O) for r in V.to_dict('records') if not (os.path.exists(f"{O}/{r['ob']}.npz") or os.path.exists(f"{O}/{r['ob']}.net"))]; print('ostalos',len(L),flush=True); t0=time.time(); s={}; fo=0
        with mp.Pool(int(sys.argv[4])) as p:
            for n,(ob,r,k) in enumerate(p.imap_unordered(kesh1,L,chunksize=4),1):
                r=r if len(r)<30 else r[:60]; s[r]=s.get(r,0)+1; fo+=k
                if n%500==0: print(time.strftime('%H:%M:%S'),n,len(L),'foto %.1f mln'%(fo/1e6),s,'ost min %.0f'%((time.time()-t0)/60/n*(len(L)-n)),flush=True)
        open(O+'/KONEC','w').write('1'); print('KONEC',s,flush=True); sys.exit()
    mp.set_start_method('fork')
    if rez=='podsadki':
        F=sorted(glob.glob(sys.argv[2]+'/*.npz')); O=sys.argv[3]; os.makedirs(O,exist_ok=True); g=np.random.default_rng(int(sys.argv[5])); KA=Karta(); A=[]; t0=time.time()
        for f in g.permutation(F)[:int(sys.argv[4])]:
            z=dict(np.load(f)); x0=vrem(z,'nebo'); L=min(1200.,x0[-1]); x0=x0[x0<L]
            if len(x0)<60: continue
            dt=np.diff(x0); zh=dt[dt<30].sum(); rate=len(x0)/max(1.,zh); B=[]
            for _ in range(10):
                P=10**g.uniform(np.log10(.06),np.log10(80)); rs=10**g.uniform(-2.8,-.5)*min(1.,rate**.5); uk=g.choice([0.,0.,.006,.03]); sh=g.choice([.3e-6,1.5e-6]); N=int(L/P); ch=g.poisson(rs*P,N+1); e=np.repeat(np.arange(N+1),ch)*P+g.uniform(0,P); e=e+g.uniform(-sh,sh,len(e))+.5*uk/(C*1e3)*(e-L/2)**2; j=np.searchsorted(x0,e); q=(j>0)&(j<len(x0)); e=e[q]; j=j[q]; e=e[(x0[j]-x0[j-1])<20]; B.append((P,rs,uk,sh,len(e),np.rint(np.sort(np.r_[x0,e])/TIK).astype(np.int64)))
            for vid in VID:
                for T in DOP:
                    Q=[]; M=[]
                    for b,q in enumerate(B):
                        for a_,b_ in okna(q[5],VID[vid][0],VID[vid][1]): Q.append(q[5][a_:b_]-q[5][a_]); M.append(b)
                    if not Q: continue
                    R,c,_,_=KA.schet(Q,vid,T,False); naj={}
                    for w,s,P1,kk,l in otbor(R,Q,T):
                        fq=P1/B[M[w]][0]; h=min([abs(fq*m-round(fq*m))/(fq*m) for m in (1,2,3,4) if round(fq*m)>0] or [1]) if fq>.2 else 1
                        if h<1e-6: naj[M[w]]=min(naj.get(M[w],(0,0)),(l,s))
                    for b,q in enumerate(B): A.append(dict(ob=os.path.basename(f)[:-4],rate=round(rate,2),vid=vid,T=T,P=q[0],rs=q[1],uk=q[2],sh=q[3],ns=q[4],zh=zh,na=q[1]*min(VID[vid][0],VID[vid][1]/(rate+q[1])),ok=int(b in naj),L=naj.get(b,(0,0))[0],s=naj.get(b,(0,0))[1]))
            pd.DataFrame(A).to_csv(O+'/podsadki.csv',index=False)
        print('KONEC',len(A),'%.0f s'%(time.time()-t0),flush=True); sys.exit()
    KE,O,kad,PR=sys.argv[2],sys.argv[3],sys.argv[4].split(','),int(sys.argv[5]); sled=len(sys.argv)>6 and sys.argv[6]=='1'; os.makedirs(O,exist_ok=True); fo=f'{O}/c_{"".join(k[0] for k in kad)}.jsonl'; got={json.loads(l)['ob'] for l in open(fo) if l.strip()} if os.path.exists(fo) else set(); F=open(fo,'a'); KA=Karta(); nr=0; gt=0.; t0=time.time(); vs=0
    def schitat(PACH):
        global nr,gt
        for q in PACH: q['R']=[]
        SV={}
        for k in kad:
            for vid in VID:
                Q=[]; M=[]
                for u,q in enumerate(PACH):
                    x=q['k'][k][0]
                    for a,b in q['k'][k][2][vid]: Q.append(x[a:b]-x[a]); M.append((u,a,b))
                if not Q: continue
                for T in DOP:
                    t1=time.time(); OZ=np.zeros((NOKT,16)); NH=np.zeros(NOKT)
                    for c0 in range(0,len(Q),4000):
                        QQ=Q[c0:c0+4000]; R,c,oz,nh=KA.schet(QQ,vid,T); OZ+=oz; NH+=nh
                        for w,s,P,kk,l in otbor(R,QQ,T):
                            u,a,b=M[c0+w]; q=PACH[u]; x,i,_=q['k'][k]; j=i[a+kk]; xx=(x[a:b]-x[a+kk[0]])*TIK; ph=xx/P; ph=(ph-np.rint(ph))*P; q['R'].append(dict(k=k[0],v=vid,T=T,a=int(a),n=int(b-a),W=round(float((x[b-1]-x[a])*TIK),2),s=int(s),P=P,L=round(l,2),t0=round(q['t0']+float(q['t'][j[0]]),7),x=[round(float(v),8) for v in xx[kk]],rz=[round(float(v)*1e6,2) for v in ph[kk]],bok=int(((abs(ph)>3.5e-6)&(abs(ph)<50e-6)).sum()),d=q['d'][j].tolist(),pi=q['pi'][j].tolist())); nr+=1
                    SV[f'{k[0]}{vid}{T}']=dict(okon=len(Q),s=round(time.time()-t1,1),NH=NH.tolist(),OZ=[[float('%.4g'%y) for y in z] for z in OZ]); gt+=time.time()-t1
        for q in PACH: F.write(json.dumps(dict(ob=q['ob'],obj=q['obj'],n=q['n'],T=round(q['T'],1),R=q['R']))+'\n')
        F.write(json.dumps(dict(ob='svod',k=SV))+'\n'); F.flush()
    with mp.Pool(PR) as p:
        while True:
            kon=os.path.exists(KE+'/KONEC'); L=[f for f in sorted(glob.glob(KE+'/*.npz')) if not f.endswith('.tmp.npz') and os.path.basename(f)[:-4] not in got]
            if not L:
                if kon or not sled: break
                time.sleep(30); continue
            PACH=[]; nab=0
            for n,q in enumerate(p.imap_unordered(chit,[(f,kad) for f in L],chunksize=8),1):
                got.add(q['ob']); vs+=1
                if 'er' in q: F.write(json.dumps(q)+'\n')
                else: PACH.append(q); nab+=q['n']
                if nab>1500000 or n==len(L):
                    if PACH: schitat(PACH)
                    PACH=[]; nab=0; print(time.strftime('%H:%M:%S'),vs,'iz',len(L),'zapisej',nr,'karta %.0f s'%gt,'vsego %.0f s'%(time.time()-t0),flush=True)
    F.close(); print('KONEC',flush=True)
