# N352 ostro352g.py : то же, что ostro352.py (правила prereg.md), но гребёнки считает видеокарта, и окно до 300 фотонов
# python3 ostro352g.py <nicer20.csv.xz> <папка> <читателей> <от> <шаг> <кадры> [NW]        |  podsadki <nicer20.csv.xz> <папка> <читателей> <сколько> [NW]
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,time,json,numpy as np,pandas as pd,multiprocessing as mp
from scipy.special import gammaln
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import ostro352 as o1
NW=300; WMAX=100.; PMIN=.05; PMAX=25.; TIK=5e-8; TT=20; TOL=TT*TIK; NOKT=9; OKON=3e6; C=o1.C; KADR=o1.KADR
KOD=r'''
#include <cupy/common.h>
extern "C" __global__ void greben(const long long* x,const int* w0,const int* wn,const int* pw,const int* pi,const int* pj,const int* nmin,const long long np,const long long a0,int* cnt,int* R,const int mx,const double tik,const double pmin,const double pmax,const int tt,const int nokt){
 long long a=a0+(long long)blockIdx.x*blockDim.x+threadIdx.x; if(a>=np) return;
 int w=pw[a],i=pi[a],j=pj[a],b=w0[w],n=wn[w]; const long long* X=x+b; long long xi=X[i]; long long D=X[j]-xi; double Ds=D*tik;
 int m0=(int)ceil(Ds/pmax); if(m0<3) m0=3; int m1=(int)floor(Ds/pmin); unsigned long long F1=(unsigned long long)(18446744073709551616.0/(double)D+0.5);
 int nm=nmin[w*nokt+nokt-1]; 
 for(int m=m0;m<=m1;m++){ unsigned long long F=F1*(unsigned long long)m; long long T=(long long)(F*(unsigned long long)tt); int s=0;
  for(int k=0;k<n;k++){ long long p=(long long)((unsigned long long)(X[k]-xi)*F); s+=((p<T)&&(p>-T)); }
  if(s>=nm){ double P=Ds/m; int o=(int)floor(log2(P/pmin)); if(o>nokt-1) o=nokt-1; if(o<0) o=0; if(s>=nmin[w*nokt+o]){ int c=atomicAdd(cnt,1); if(c<mx){ R[c*5]=w; R[c*5+1]=i; R[c*5+2]=j; R[c*5+3]=m; R[c*5+4]=s; } } }
 } }
'''
def porogi(n,W,okon=OKON):
    o=np.arange(NOKT); P=PMIN*2.**(o+.5); N=n*n/8*np.maximum(.75*W/P*.7,1)*okon; lam=(n-2)*2*TOL/P; r=[]
    for l,q in zip(lam,N):
        k=1; z=l
        while z*q>100 and k<40: k+=1; z*=l/k
        r.append(k+2)
    return r
def okna(x,nw):
    """x: целые отсчёты по 50 нс; -> [(a,b)]"""
    L=[]; a=0; N=len(x); W=int(WMAX/TIK)
    while a<N-12:
        b=min(a+nw,int(np.searchsorted(x,x[a]+W))); n=b-a
        if n>=12 and x[b-1]-x[a]>.5/TIK: L.append((a,b))
        a+=max(n//2,1)
        if b>=N: break
    return L
class Karta:
    def __init__(s):
        import cupy as cp; s.cp=cp; s.f=cp.RawModule(code=KOD).get_function('greben'); s.MX=4000000; s.R=cp.zeros((s.MX,5),cp.int32); s.cnt=cp.zeros(1,cp.int32)
    def schet(s,Q,ozh=True):
        """Q: список окон (целые отсчёты от первого фотона) -> записи (w,i,j,m,s), ожидание по октавам [okt,k], число гребёнок по октавам"""
        cp=s.cp; wn=np.array([len(q) for q in Q],np.int32); w0=np.r_[0,np.cumsum(wn)[:-1]].astype(np.int32); x=np.concatenate(Q).astype(np.int64); nm=np.array([porogi(len(q),(q[-1]-q[0])*TIK) for q in Q],np.int32)
        A=[]; 
        for w,q in enumerate(Q):
            i,j=np.triu_indices(len(q),1); k=(q[j]-q[i])>=(q[-1]-q[0])/2; A.append((np.full(k.sum(),w,np.int32),i[k].astype(np.int32),j[k].astype(np.int32)))
        pw,pi,pj=[np.concatenate([a[u] for a in A]) for u in range(3)]; D=(x[w0[pw]+pj]-x[w0[pw]+pi]).astype(float); rab=D*wn[pw]; por=np.argsort(-rab,kind='stable'); pw,pi,pj,D=pw[por],pi[por],pj[por],D[por]
        g=[cp.asarray(v) for v in (x,w0,wn,pw,pi,pj,nm.ravel())]; n=len(pw); s.cnt[...]=0; BL=256
        # порциями, чтобы одно ядро не считало дольше секунды
        sh=max(1,int(2e11/max(1.,rab.mean()*TIK/PMIN)))//BL*BL or BL
        for a in range(0,n,sh): s.f(((min(sh,n-a)+BL-1)//BL,),(BL,),(*g,np.int64(n),np.int64(a),s.cnt,s.R,np.int32(s.MX),np.float64(TIK),np.float64(PMIN),np.float64(PMAX),np.int32(TT),np.int32(NOKT)))
        c=int(s.cnt[0]); R=cp.asnumpy(s.R[:min(c,s.MX)]); OZ=np.zeros((NOKT,20)); NH=np.zeros(NOKT)
        if ozh:
            Ds=cp.asarray(D*TIK); nn=cp.asarray(wn[pw].astype(float)); c1=2*TOL*(nn-2)/Ds
            for o in range(NOKT):
                lo=cp.maximum(cp.maximum(cp.floor(Ds/(PMIN*2.**(o+1)))+1,cp.ceil(Ds/PMAX)),3) if o<NOKT-1 else cp.maximum(cp.ceil(Ds/PMAX),3); hi=cp.floor(Ds/(PMIN*2.**o)); k_=hi>=lo; a_,b_=lo[k_]-.5,hi[k_]+.5; cc=c1[k_]; NH[o]=float((b_-a_).sum())
                for k in range(1,20): OZ[o,k]=float((cc**k*(b_**(k+1)-a_**(k+1))).sum())/(k+1)/np.exp(gammaln(k+1))
        return R,c,OZ,NH
def otbor(R,Q):
    """записи -> по окнам: до пяти разных гребёнок, самые неслучайные первыми: (w, сколько, P, номера фотонов, lnE на всё окно)"""
    O=[]
    if not len(R): return O
    for w,d in pd.DataFrame(R,columns=['w','i','j','m','s']).groupby('w'):
        x=Q[w]*TIK; n=len(x); W=x[-1]; P=(x[d.j.values]-x[d.i.values])/d.m.values; k=d.s.values-2; L=k*np.log((n-2)*2*TOL/P)-gammaln(k+1)+np.log(1+n*n/8*.53*W/P); vz=[]
        for q in np.argsort(L)[:3000]:
            i,p=int(d.i.values[q]),P[q]; u=(x-x[i])/p; kk=np.flatnonzero(abs(u-np.rint(u))<TOL/p); s=set(kk.tolist())
            if any(len(s&v)>=min(len(s),len(v))-1 for v in vz): continue
            vz.append(s); O.append((w,len(kk),float(p),kk,float(L[q])))
            if len(vz)>=5: break
    return O
def chitatel(a):
    r,kadry,nw=a
    try:
        d,s=o1.chitat(r)
        if d is None: return dict(ob=r['ob'],er=s)
        q=dict(ob=r['ob'],obj=str(r['obj']),n=len(d['t']),t0=float(d['t'][0]),T=float(d['t'][-1]-d['t'][0]),shag=d['shag'],d=d['d'].astype(np.int8),pi=d['pi'].astype(np.int16),t=d['t']-d['t'][0],c=d['c']-d['c'][0],k={})
        for f in kadry:
            x=np.rint((q['t']+KADR[f]*q['c'])/TIK).astype(np.int64); i=np.argsort(x,kind='stable'); q['k'][f]=(x[i],i,okna(x[i],nw))
        return q
    except Exception as e: return dict(ob=r['ob'],er=repr(e)[:150])
def zapis(q,f,z,Q):
    a,b=z[0]; w,s,P,kk,L=z[1]; x,i,_=q['k'][f]; j=i[a+kk]; return dict(k=f[0],a=int(a),n=int(b-a),W=round(float((x[b-1]-x[a])*TIK),3),s=int(s),P=float(P),L=round(L,2),t0=round(q['t0']+float(q['t'][j[0]]),7),x=[round(float(v),8) for v in (x[a+kk]-x[a+kk[0]])*TIK],d=q['d'][j].tolist(),pi=q['pi'][j].tolist())
if __name__=='__main__':
    mp.set_start_method('fork'); rez=sys.argv[1]
    if rez=='podsadki':
        V=pd.read_csv(sys.argv[2],dtype={'ob':str,'mes':str}); O=sys.argv[3]; os.makedirs(O,exist_ok=True); nw=int(sys.argv[6]) if len(sys.argv)>6 else NW; V=V[(V.exp>300)&(V.exp<20000)&(V.r>.3)].sample(int(sys.argv[5]),random_state=7); g=np.random.default_rng(3); A=[]
        with mp.Pool(int(sys.argv[4])) as p:
            it=p.imap_unordered(chitatel,[(r,['nebo'],nw) for r in V.to_dict('records')]); KA=Karta(); t0=time.time()
            for n,q in enumerate(it,1):
                if 'er' in q: continue
                x0=q['t']+q['c']; L=min(600.,x0[-1]); x0=x0[x0<L]
                if len(x0)<60: continue
                rate=len(x0)/max(1.,np.diff(x0)[np.diff(x0)<30].sum())
                for _ in range(8):
                    P=10**g.uniform(np.log10(.06),np.log10(20)); rs=10**g.uniform(-2.2,-.2)*min(1.,rate); uk=g.choice([0.,0.,.006,.03]); N=int(L/P); ch=g.poisson(rs*P,N+1); e=np.repeat(np.arange(N+1),ch)*P+g.uniform(0,P); e=e+g.normal(0,.3e-6,len(e))+.5*uk/(C*1e3)*(e-L/2)**2; j=np.searchsorted(x0,e); z=(j>0)&(j<len(x0)); e=e[z]; j=j[z]; e=e[(x0[j]-x0[j-1])<20]; x=np.rint(np.sort(np.r_[x0,e])/TIK).astype(np.int64); ok_=okna(x,nw)
                    if not ok_: continue
                    Q=[x[a:b]-x[a] for a,b in ok_]; R,c,_,_=KA.schet(Q,False); B=otbor(R,Q); ok=lu=0; Ls=0.
                    for w,s,P1,kk,l in B:
                        f=P1/P; h=min([abs(f*m-round(f*m))/(f*m) for m in (1,2,3,4) if round(f*m)>0] or [1]) if f>.2 else 1
                        if h<3e-7: ok=1; lu=max(lu,s); Ls=min(Ls,l)
                    A.append(dict(ob=q['ob'],rate=round(rate,2),P=P,rs=rs,uk=uk,ns=len(e),T=float(L),na=rs*min(WMAX,nw/(rate+rs)),ok=ok,lu=lu,L=Ls,zap=c))
                if n%10==0: pd.DataFrame(A).to_csv(O+'/podsadki.csv',index=False); print(time.strftime('%H:%M:%S'),n,len(V),len(A),sum(v['ok'] for v in A),flush=True)
        pd.DataFrame(A).to_csv(O+'/podsadki.csv',index=False); print('KONEC',flush=True); sys.exit()
    V=pd.read_csv(sys.argv[1],dtype={'ob':str,'mes':str}); O=sys.argv[2]; PR,a0,sh=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); kad=sys.argv[6].split(','); nw=int(sys.argv[7]) if len(sys.argv)>7 else NW; os.makedirs(O,exist_ok=True)
    V=V.sample(frac=1,random_state=1).reset_index(drop=True).iloc[a0::sh]; f=f'{O}/g{a0}_{sh}_{"".join(k[0] for k in kad)}_{nw}.jsonl'; got={json.loads(l)['ob'] for l in open(f) if l.strip()} if os.path.exists(f) else set(); L=[(r,kad,nw) for r in V.to_dict('records') if r['ob'] not in got]; print('ostalos',len(L),flush=True); F=open(f,'a'); nr=0; E=0.; gt=0.; t0=time.time()
    with mp.Pool(PR) as p:
        it=p.imap_unordered(chitatel,L,chunksize=2); KA=Karta(); PACH=[]; nab=0
        def schitat(PACH):
            global nr,gt
            Q=[]; M=[]
            for u,q in enumerate(PACH):
                for k in kad:
                    x,i,ok_=q['k'][k]
                    for a,b in ok_: Q.append(x[a:b]-x[a]); M.append((u,k,(a,b)))
            for q in PACH: q['R']=[]
            SV={k:(np.zeros((NOKT,20)),np.zeros(NOKT),0) for k in kad}
            if Q:
                t1=time.time()
                for k in kad:   # каждый отсчёт времени своим счётом, чтобы ожидание было отдельным
                    I=[w for w,m in enumerate(M) if m[1]==k]
                    for c0 in range(0,len(I),1500):
                        J=I[c0:c0+1500]; QQ=[Q[w] for w in J]; R,c,OZ,NH=KA.schet(QQ); SV[k]=(SV[k][0]+OZ,SV[k][1]+NH,SV[k][2]+len(J))
                        for z in otbor(R,QQ): u,_,ab=M[J[z[0]]]; PACH[u]['R'].append(zapis(PACH[u],k,(ab,z),QQ)); nr+=1
                gt+=time.time()-t1
            for q in PACH: F.write(json.dumps(dict(ob=q['ob'],obj=q['obj'],n=q['n'],T=round(q['T'],1),shag=q['shag'],okon=len(q['k'][kad[0]][2]),R=q['R']))+'\n')
            F.write(json.dumps(dict(ob='svod',k={k:dict(okon=v[2],NH=v[1].tolist(),OZ=[[float('%.4g'%y) for y in z] for z in v[0]]) for k,v in SV.items()}))+'\n'); F.flush()
        for n,q in enumerate(it,1):
            if 'er' in q: F.write(json.dumps(q)+'\n')
            else: PACH.append(q); nab+=len(q['k'][kad[0]][2]); E+=q['T']
            if nab>=1500 or n==len(L): schitat(PACH); PACH=[]; nab=0
            if n%200==0: print(time.strftime('%H:%M:%S'),n,'iz',len(L),'zapisej',nr,'karta %.0f s'%gt,'ost min %.0f'%((time.time()-t0)/60/n*(len(L)-n)),flush=True)
    F.flush(); print('KONEC',flush=True)
