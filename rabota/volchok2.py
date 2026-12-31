# N314 volchok2.py <spisok.parquet> <papka vyhoda> <processov> <maks razmer MB> : summy spektrov moshchnosti, okna do 1 Gc, tochnye hvosty (metod perevala)
import sys,os,json,time,numpy as np,pandas as pd,requests
from multiprocessing import get_context
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import nic
import scipy.fft as sf
from scipy.ndimage import median_filter,gaussian_filter1d
from scipy.special import ndtr,log_ndtr
FS=8192; F0=10.; F1=2048.; B0='https://nasa-heasarc.s3.amazonaws.com/'; TT=(512,128,32); LO={T:int(F0*T) for T in TT}; HI={T:int(F1*T) for T in TT}; NC={T:HI[T]-LO[T] for T in TT}
SH={512:(1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256,384,512),128:(1,2,3,4,6,8,12,16,24,32,48,64,96,128),32:(1,2,3,4,6,8,12,16,24,32)}; ST=('ravn','foton','zhestk')
def nach(sm):
    global S,GZ,ZZ,SM; from requests.adapters import HTTPAdapter
    S=requests.Session(); S.mount('https://',HTTPAdapter(max_retries=4)); S.headers.update({'User-Agent':'python-requests (citizen astronomy research)'}); z=np.load(os.path.join(os.path.dirname(os.path.abspath(nic.__file__)),'zem.npz')); GZ,ZZ=z['g'],z['z']; SM=sm
def bari(r,t,to,Xo):
    from scipy.interpolate import CubicSpline
    n=nic.napr(r['ra'],r['dec']); u,i=np.unique(to,return_index=True); rI=CubicSpline(u,(Xo[i]@n)/nic.C); a=max(np.searchsorted(GZ,t[0])-4,0); e=np.searchsorted(GZ,t[-1])+4; rE=CubicSpline(GZ[a:e],(ZZ[a:e]@n)/nic.C); return u,rI,rE
def kuski(r,b,o,TK=512,mn=60,pl=50,ph=1000,vspl=True):
    """-> [(a0,dlina,x baricentr. ot a0,PI,detektor)], vspleski vyrezany"""
    h,t,pi,dd,G=nic.sobyt(b); to,Xo=nic.orbita(o); s=(pi>=pl)&(pi<=ph); t=t[s]; dd=dd[s]; pi=pi[s]
    if len(t)<200: return []
    if (np.diff(t)<0).any(): q=np.argsort(t,kind='stable'); t=t[q]; dd=dd[q]; pi=pi[q]
    u,rI,rE=bari(r,t,to,Xo); G=G[np.argsort(G[:,0])]; H=[list(G[0])]
    for x in G[1:]:
        if x[0]-H[-1][1]<2: H[-1][1]=max(x[1],H[-1][1])
        else: H.append(list(x))
    O=[]
    for g0,g1 in H:
        g0=max(g0,u[0]); g1=min(g1,u[-1])
        for j in range(int(np.ceil((g1-g0)/TK))):
            a0=g0+j*TK; a1=min(a0+TK,g1)
            if a1-a0<mn: continue
            i0,i1=np.searchsorted(t,[a0,a1])
            if i1-i0<100: continue
            q=t[i0:i1]; p_=pi[i0:i1]; d_=dd[i0:i1]
            if vspl:
                c=np.bincount((q-a0).astype(int),minlength=int(np.ceil(a1-a0)))[:int(np.ceil(a1-a0))]; me=np.median(c); pl_=c>max(1.8*me,me+8*np.sqrt(me+2))
                if 0<pl_.sum()<.4*len(c):
                    pl_=np.convolve(pl_,np.ones(5),'same')>0; k=~pl_[np.minimum((q-a0).astype(int),len(c)-1)]; q,p_,d_=q[k],p_[k],d_[k]
            if len(q)<100: continue
            w=np.minimum(np.arange(a0,a1+1.5,1.),u[-1]); c=rI(w)+rE(w); O.append((a0,a1-a0,(q-a0)+(np.interp(q,w,c)-c[0]),p_,d_))
    return O
def rabota(r):
    big=r['sz']>1.5e8
    if big: SM.acquire()
    try:
        b=None
        for po in range(4):
            try:
                q=S.get(B0+r['k'],timeout=600)
                if q.status_code==200: b=q.content; break
            except Exception: pass
            time.sleep(2+3*po)
        if b is None: return r['gid'],r['p'],'net',None,0
        nid=r['p'].rstrip('/').split('/')[-1]; o=S.get(B0+r['p']+f'auxil/ni{nid}.orb.gz',timeout=60)
        if o.status_code!=200: return r['gid'],r['p'],'net orbity',None,0
        K=kuski(r,b,o.content); del b
        if not K: return r['gid'],r['p'],'malo',None,0
        N=FS*512; A={T:np.zeros((3,NC[T]),np.float64) for T in TT}; W={T:[] for T in TT}; pk=[]; nn=0
        for a0,L,x,p_,d in K:
            ix=(x*FS).astype(np.int64); g=(ix>=0)&(ix<N); ix=ix[g]; hd=p_[g]>=200; nn+=len(ix); v=np.bincount(ix,minlength=N).astype(np.float32); vh=np.bincount(ix[hd],minlength=N).astype(np.float32) if hd.sum()>100 else None
            l1=v.reshape(512,-1).sum(1)
            for T in TT:
                m=512//T; V=v.reshape(m,-1); c=V.sum(1); lc=l1.reshape(m,T); cv=np.clip(T*((lc**2).sum(1)-c)/np.maximum(c,1)**2,1.,1e4); ok=(c>60)&(cv<(8. if T==512 else 2.))
                if not ok.any(): continue
                X=sf.rfft(V[ok],axis=1)[:,LO[T]:HI[T]]; P=(X.real**2+X.imag**2)*(2./c[ok])[:,None]; w=c[ok]/1e4; A[T][0]+=P.sum(0); A[T][1]+=(P*w[:,None]).sum(0); wh=np.zeros(int(ok.sum()))
                if vh is not None:
                    Vh=vh.reshape(m,-1)[ok]; ch=Vh.sum(1); kh=ch>60
                    if kh.any(): X=sf.rfft(Vh[kh],axis=1)[:,LO[T]:HI[T]]; wh[kh]=ch[kh]/1e4; A[T][2]+=((X.real**2+X.imag**2)*(2./ch[kh]*wh[kh])[:,None]).sum(0)
                W[T]+=[(round(float(a),4),round(float(h_),4),round(float(e),2)) for a,h_,e in zip(w,wh,cv[ok])]; j=np.argwhere(P>38.)
                if len(j)>40: j=j[np.argsort(-P[j[:,0],j[:,1]])[:40]]
                kk=np.flatnonzero(ok); pk+=[(T,round(a0+float(kk[a])*T,1),round((e+LO[T])/T,4),round(float(P[a,e]),1)) for a,e in j]
        s=[(T,)+x for T in TT for x in skan(A[T],W[T],T,3,1e-9)]
        return r['gid'],r['p'],'ok',(nid,K[0][0],nn,{T:(A[T].astype(np.float32),W[T]) for T in TT},pk,s),r['ep']
    except Exception as ex: return r['gid'],r['p'],repr(ex)[:120],None,0
    finally:
        if big: SM.release()
def fon(S,T):
    b=T//4; n=len(S)//b; m=S[:n*b].reshape(n,b).mean(1); m=median_filter(m,49,mode='nearest'); m=gaussian_filter1d(m,5,mode='nearest'); return np.interp(np.arange(len(S)),(np.arange(n)+.5)*b,m)
def hvost(w,cv,W):
    """funkciya z -> log10 p dlya summy s vesami w i svyazannost'yu cv: metod perevala"""
    f=1+(cv-1)*(1-1./W); f=np.minimum(f,W); a=W/f; b=w*f
    # sgruppirovat' pohozhie
    if len(a)>400:
        q=np.round(np.log(b)*12)*1000+np.round(np.log(a)*12); u,i=np.unique(q,return_inverse=True); n=np.bincount(i); a2=np.bincount(i,a); b=np.bincount(i,b)/n; a=a2
    mu=(a*b).sum(); sd=np.sqrt((a*b*b).sum()); s=(1-np.logspace(0,-5,90))/b.max(); s=s[1:]; q=1-b[None]*s[:,None]; K=-(a[None]*np.log(q)).sum(1); K1=(a[None]*b[None]/q).sum(1); K2=(a[None]*b[None]**2/q**2).sum(1); om=np.sqrt(np.maximum(2*(s*K1-K),1e-12)); u=s*np.sqrt(K2); lq=log_ndtr(-om); fi=-.5*om**2-.9189385; lp=np.logaddexp(lq,fi+np.log(np.maximum(1/u-1/om,1e-300))) ; z=(K1-mu)/sd; g=np.isfinite(lp)&(om>.3); return mu,sd,z[g],lp[g]/2.302585
def skan(S,Ws,T,nt=6,pmin=1e-7):
    """-> [(summa,shirina,f1,f2,z,log10 p,z v okne vchetvero shire)]"""
    R=[]; Ws=np.array(Ws,float).reshape(-1,3); lm=np.log10(pmin)
    if not len(Ws): return R
    for q in range(3):
        w=np.ones(len(Ws)) if q==0 else Ws[:,q-1]; g=w>0
        if g.sum()<1: continue
        w=w[g]; cv=Ws[g,2]; c=fon(S[q].astype(np.float64),T); D=S[q]/np.maximum(c,1e-9)-1.; cs=np.r_[0.,np.cumsum(D)]; L=[]; Zs={}
        for W in SH[T]:
            mu,sd,zg,lg=hvost(w,cv,W); z=(cs[W:]-cs[:-W])*(mu/W/sd); Zs[W]=z; i=np.argpartition(-z,60)[:60]; lp=np.interp(z[i],zg,lg); lp=np.where(z[i]>zg[-1],lg[-1],np.where(z[i]<zg[0],0,lp)); L+=[(float(a),float(z[j]),int(j),W) for a,j in zip(lp,i) if a<lm]
        L.sort(); U=[]
        for a,z_,j,W in L:
            if all(j+W<=u[2]-T//8 or j>=u[2]+u[3]+T//8 for u in U): U.append((a,z_,j,W))
            if len(U)>=nt: break
        for a,z_,j,W in U:
            W4=min([x for x in SH[T] if x>=4*W] or [SH[T][-1]]); jj=np.clip(j+W//2-W4//2,0,len(Zs[W4])-1); R.append((ST[q],W,round((j+LO[T])/T,4),round((j+W-1+LO[T])/T,4),round(z_,2),round(a,1),round(float(Zs[W4][jj]),1)))
    return R
def glav():
    L=pd.read_parquet(sys.argv[1]); OUT=sys.argv[2]; os.makedirs(OUT,exist_ok=True); L=L[L.sz<=float(sys.argv[4])*1e6]; fv=OUT+'/vol.jsonl'; got=set()
    if os.path.exists(fv):
        for l in open(fv):
            try: q=json.loads(l)
            except Exception: continue
            if 'cel' in q: got.add(q['cel'])
    L=L[~L.gid.isin(got)].copy(); L['ep']=0
    for g,d in L.groupby('gid'): t=d.t0.sort_values(); L.loc[t.index,'ep']=np.r_[0,np.cumsum(np.diff(t.values)>40*86400)]
    ost=L.groupby('gid').size().to_dict(); im=L.groupby('gid')['obj'].first().to_dict(); dl=[r._asdict() for r in L[['gid','p','k','sz','ra','dec','ep']].itertuples(index=False)]; print('nablyudenij',len(dl),'celej',len(ost),'GB',round(L.sz.sum()/1e9,1),flush=True)
    cx=get_context('spawn'); sm=cx.Semaphore(3); Z={}; t0=time.time(); F=open(fv,'a'); nob=0; vg=max(1.,L.sz.sum()); gb=0.; szd=dict(zip(L.p,L.sz))
    with cx.Pool(int(sys.argv[3]),initializer=nach,initargs=(sm,),maxtasksperchild=40) as pool:
        for gid,p,st,O,ep in pool.imap_unordered(rabota,dl,chunksize=1):
            nob+=1; ost[gid]-=1; gb+=szd[p]
            if O is not None:
                nid,ta,nn,Q,pk,r=O; q=dict(g=int(gid),o=nid,t=round(ta,1),n=nn,M=len(Q[512][1]))
                if r: q['s']=r
                if pk: q['pk']=sorted(pk,key=lambda x:-x[3])[:30]
                F.write(json.dumps(q)+'\n'); z=Z.setdefault(gid,{})
                for nm in ('vse',f'ep{ep}'):
                    d=z.setdefault(nm,dict(t=[ta,ta],n=0,nab=0,S={T:np.zeros((3,NC[T]),np.float64) for T in TT},W={T:[] for T in TT})); d['t']=[min(d['t'][0],ta),max(d['t'][1],ta)]; d['n']+=nn; d['nab']+=1
                    for T in TT: d['S'][T]+=Q[T][0]; d['W'][T]+=Q[T][1]
            else: F.write(json.dumps(dict(g=int(gid),o=p.rstrip('/').split('/')[-1],st=st))+'\n')
            if ost[gid]==0:
                z=Z.pop(gid,{}); R=dict(cel=int(gid),im=im[gid])
                for nm,d in z.items():
                    if nm!='vse' and len(z)==2: continue
                    R[nm]=dict(t=[round(float(x)) for x in d['t']],n=int(d['n']),nab=d['nab'],**{str(T):dict(M=len(d['W'][T]),s=skan(d['S'][T],d['W'][T],T,8,1e-7)) for T in TT})
                    if nm=='vse' and len(d['W'][128]): w=np.array(d['W'][128])[:,0]*1e4; me=d['S'][128][1].sum()/NC[128]/max(1e-9,(w/1e4).sum()); R['predel']=round(float(np.sqrt(2*7*2*np.sqrt((w**2).sum()*24)/ (w**2).sum()/np.sqrt(1.)*1.)) ,5); np.savez_compressed(f'{OUT}/s{gid}.npz',S128=d['S'][128].astype(np.float32),S32=d['S'][32].astype(np.float32),W128=np.array(d['W'][128],np.float32))
                F.write(json.dumps(R)+'\n'); F.flush()
            if nob%25==0: F.flush(); print(time.strftime('%H:%M:%S'),nob,'iz',len(dl),'st',st,'zhivyh',len(Z),'GB',round(gb/1e9,1),'ostalos min',round((time.time()-t0)/60*max((len(dl)-nob)/nob,(vg-gb)/gb),1),flush=True)
    print('KONEC',flush=True)
if __name__=='__main__': glav()
