# N315 rxte.py <spisok.parquet> <papka> <processov> [istochnik|vse] : summy spektrov moshchnosti po vsemu arhivu RXTE, okna do 1 Gc (kak volchok2 dlya NICER)
import sys,os,re,json,time,zlib,numpy as np,pandas as pd,requests
from multiprocessing import get_context
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import nic
import volchok2 as v2
from volchok2 import skan,TT,LO,HI,NC,FS
import scipy.fft as sf
B0='https://nasa-heasarc.s3.amazonaws.com/'; REF=55197.000766018520
def nach(sm):
    global S,GZ,ZZ,SM; SM=sm; from requests.adapters import HTTPAdapter
    S=requests.Session(); S.mount('https://',HTTPAdapter(max_retries=4)); S.headers.update({'User-Agent':'python-requests (citizen astronomy research)'}); z=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'zemn.npz')); GZ,ZZ=z['g'],z['z']
def vzyat(k):
    for po in range(4):
        try:
            q=S.get(B0+k,timeout=600)
            if q.status_code==200: return q.content
            if q.status_code==404: return None
        except Exception: pass
        time.sleep(2+3*po)
    return None
def fajl(b,ra,dec):
    """NuSTAR: -> vremya, PI (3-31 keV) u istochnika, GTI, centr"""
    T=nic.tablicy(nic.raspak(b)); e=[x for x in T if x[0]=='EVENTS'][0]; g=[x for x in T if x[0]=='GTI'][0][2]; h,a=e[1],e[2]; n={h['TTYPE%d'%i]:i for i in range(1,int(h['TFIELDS'])+1)}; f=lambda k,c: float(h['%s%d'%(k,n[c])]); t=a['TIME'].astype('f8'); pi=a['PI'].astype(np.int32); X=a['X'].astype(np.float32); Y=a['Y'].astype(np.float32); G=np.stack([g['START'].astype('f8'),g['STOP'].astype('f8')],1); del a,e,T
    x0=f('TCRPX','X')+(ra-f('TCRVL','X'))*np.cos(np.radians(dec))/f('TCDLT','X'); y0=f('TCRPX','Y')+(dec-f('TCRVL','Y'))/f('TCDLT','Y'); s=(pi>=35)&(pi<=750); u=np.arange(-60,61,4.); q=np.histogram2d(X[s]-x0,Y[s]-y0,[u,u])[0]; from scipy.ndimage import gaussian_filter; q=gaussian_filter(q,1.5); i,j=np.unravel_index(int(q.argmax()),q.shape); xc,yc=x0+u[i]+2,y0+u[j]+2; d=np.hypot(X-xc,Y-yc); temp=(s&(d<25)).sum()/max(1.,(G[:,1]-G[:,0]).sum()); R=25. if temp<3 else (36. if temp<30 else 50.); k=s&(d<R); return t[k],pi[k],G,(round(float(u[i]+2),1),round(float(u[j]+2),1),round(float(temp),2))
def kuski(r,TK=512,mn=60):
    from scipy.interpolate import CubicSpline
    E=[]; md=[]
    for m in 'AB':
        b=vzyat(f"{r['pap']}event_cl/nu{r['ob']}{m}01_cl.evt.gz")
        if b is None: continue
        q=fajl(b,r['ra'],r['dec']); del b
        if len(q[0])<200: continue
        E.append(q); md.append(str(q[3]))
    if not E: return [],md
    t=np.concatenate([q[0] for q in E]); ph=np.concatenate([q[1] for q in E]); G=E[0][2]; i=np.argsort(t,kind='stable'); t,ph=t[i],ph[i]; b=vzyat(f"{r['pap']}auxil/nu{r['ob']}_orb.fits.gz")
    if b is None: return [],md+['net orbity']
    to,Xo=nic.orbita(b); u,i=np.unique(to,return_index=True); o=(u,Xo[i]); n=nic.napr(r['ra'],r['dec']); rI=CubicSpline(o[0],(o[1]@n)/nic.C); a=max(np.searchsorted(GZ,t[0])-4,0); e=np.searchsorted(GZ,t[-1])+4; rE=CubicSpline(GZ[a:e],(ZZ[a:e]@n)/nic.C); G=G[np.argsort(G[:,0])]; M=[list(G[0])]
    for x in G[1:]:
        if x[0]-M[-1][1]<2: M[-1][1]=max(x[1],M[-1][1])
        else: M.append(list(x))
    O=[]
    for g0,g1 in M:
        g0=max(g0,o[0][0],t[0]); g1=min(g1,o[0][-1],t[-1])
        for j in range(int(np.ceil((g1-g0)/TK))):
            a0=g0+j*TK; a1=min(a0+TK,g1)
            if a1-a0<mn: continue
            i0,i1=np.searchsorted(t,[a0,a1])
            if i1-i0<100: continue
            q=t[i0:i1]; p_=ph[i0:i1]; m=int(np.ceil(a1-a0)); s_=np.minimum((q-a0).astype(int),m-1); c=np.bincount(s_,minlength=m); me=np.median(c); pl=c>max(1.6*me,me+8*np.sqrt(me+2))
            if 0<pl.sum()<.4*len(c):
                pl=np.convolve(pl,np.ones(7),'same')>0; k=~pl[s_]; q,p_=q[k],p_[k]
            if len(q)<100: continue
            w=np.minimum(np.arange(a0,a1+1.5,1.),o[0][-1]); c=rI(w)+rE(w); O.append((a0,a1-a0,(q-a0)+(np.interp(q,w,c)-c[0]),p_))
    return O,md
def rabota(r):
    t0=time.time(); big=r['sz']>2.5e8
    if big: SM.acquire()
    try:
        K,md=kuski(r)
        if not K: return r['im'],r['ob'],'pusto '+','.join(md)[:80],None,r['ep']
        N=FS*512; A={T:np.zeros((3,NC[T]),np.float64) for T in TT}; W={T:[] for T in TT}; pk=[]; nn=0
        for a0,L,x,p_ in K:
            ix=(x*FS).astype(np.int64); g=(ix>=0)&(ix<N); ix=ix[g]; hd=p_[g]>=(np.median(p_) if len(p_) else 0); nn+=len(ix); v=np.bincount(ix,minlength=N).astype(np.float32); vh=np.bincount(ix[hd],minlength=N).astype(np.float32) if hd.sum()>100 else None; l1=v.reshape(512,-1).sum(1)
            for T in TT:
                m=512//T; V=v.reshape(m,-1); c=V.sum(1); lc=l1.reshape(m,T); cv=np.clip(T*((lc**2).sum(1)-c)/np.maximum(c,1)**2,1.,1e4); ok=(c>60)&(cv<(8. if T==512 else 2.))
                if not ok.any(): continue
                X=sf.rfft(V[ok],axis=1)[:,LO[T]:HI[T]]; P=(X.real**2+X.imag**2)*(2./c[ok])[:,None]; w=c[ok]/1e4; A[T][0]+=P.sum(0); A[T][1]+=(P*w[:,None]).sum(0); wh=np.zeros(int(ok.sum()))
                if vh is not None:
                    Vh=vh.reshape(m,-1)[ok]; ch=Vh.sum(1); kh=ch>60
                    if kh.any(): X=sf.rfft(Vh[kh],axis=1)[:,LO[T]:HI[T]]; wh[kh]=ch[kh]/1e4; A[T][2]+=((X.real**2+X.imag**2)*(2./ch[kh]*wh[kh])[:,None]).sum(0)
                W[T]+=[(round(float(a),4),round(float(h_),4),round(float(e),2)) for a,h_,e in zip(w,wh,cv[ok])]; j=np.argwhere(P>40.)
                if len(j)>40: j=j[np.argsort(-P[j[:,0],j[:,1]])[:40]]
                kk=np.flatnonzero(ok); pk+=[(T,round(a0+float(kk[a])*T,1),round((e+LO[T])/T,4),round(float(P[a,e]),1)) for a,e in j]
        s=[(T,)+x for T in TT for x in skan(A[T],W[T],T,3,1e-9)]
        return r['im'],r['ob'],'ok',(K[0][0],nn,{T:(A[T].astype(np.float32),W[T]) for T in TT},pk,s,round(sum(k[1] for k in K)),round(time.time()-t0,1),md),r['ep']
    except Exception as ex: return r['im'],r['ob'],repr(ex)[:160],None,r['ep']
    finally:
        if big: SM.release()
def glav():
    L=pd.read_parquet(sys.argv[1]); OUT=sys.argv[2]; os.makedirs(OUT,exist_ok=True); fv=OUT+'/vol.jsonl'; got=set()
    if len(sys.argv)>4 and sys.argv[4]!='vse': L=L[L.im.isin(sys.argv[4].split('|'))]
    if os.path.exists(fv):
        for l in open(fv):
            try: q=json.loads(l)
            except Exception: continue
            if 'cel' in q: got.add(q['cel'])
    L=L[~L.im.isin(got)].copy(); L['ep']=0; L['ti']=L.met
    for g,d in L.groupby('im'): t=d.ti.sort_values(); L.loc[t.index,'ep']=np.r_[0,np.cumsum(np.diff(t.values)>40*86400)]
    por=L.groupby('im').sz.sum().sort_values(); L['por']=L.im.map({k:i for i,k in enumerate(por.index)}); L=L.sort_values(['por','met']); ost=L.groupby('im').size().to_dict(); dl=[r._asdict() for r in L[['im','ob','pap','keys','sz','ra','dec','ep']].itertuples(index=False)]; vg=L.sz.sum(); szd=dict(zip(L.ob,L.sz)); print('nablyudenij',len(dl),'celej',len(ost),'GB',round(vg/1e9,1),flush=True); t0=time.time(); Z={}; nob=0; gb=0.; F=open(fv,'a')
    cx=get_context('spawn'); sm=cx.Semaphore(2)
    with cx.Pool(int(sys.argv[3]),initializer=nach,initargs=(sm,),maxtasksperchild=40) as pool:
        for im,ob,st,O,ep in pool.imap_unordered(rabota,dl,chunksize=1):
            nob+=1; ost[im]-=1; gb+=szd[ob]
            if O is not None:
                ta,nn,Q,pk,r,ek,sek,md=O; q=dict(im=im,o=ob,t=round(ta,1),n=nn,ek=ek,M=len(Q[512][1]),sek=sek,md=md[:4])
                if r: q['s']=r
                if pk: q['pk']=sorted(pk,key=lambda x:-x[3])[:30]
                F.write(json.dumps(q)+'\n'); z=Z.setdefault(im,{})
                for nm in ('vse',f'ep{ep}'):
                    d=z.setdefault(nm,dict(t=[ta,ta],n=0,nab=0,ek=0,S={T:np.zeros((3,NC[T]),np.float64) for T in TT},W={T:[] for T in TT})); d['t']=[min(d['t'][0],ta),max(d['t'][1],ta)]; d['n']+=nn; d['nab']+=1; d['ek']+=ek
                    for T in TT: d['S'][T]+=Q[T][0]; d['W'][T]+=Q[T][1]
            else: F.write(json.dumps(dict(im=im,o=ob,st=st))+'\n')
            if ost[im]==0:
                z=Z.pop(im,{}); R=dict(cel=im)
                for nm,d in z.items():
                    if nm!='vse' and len(z)==2: continue
                    R[nm]=dict(t=[round(float(x)) for x in d['t']],n=int(d['n']),nab=d['nab'],ek=d['ek'],**{str(T):dict(M=len(d['W'][T]),s=skan(d['S'][T],d['W'][T],T,8,1e-7)) for T in TT})
                    if nm=='vse' and len(d['W'][128]): w=np.array(d['W'][128])[:,0]*1e4; R['predel']=round(float(np.sqrt(2*7*2*np.sqrt((w**2).sum()*24)/(w**2).sum())),5); np.savez_compressed(f"{OUT}/s_{im.replace(' ','_').replace('/','_')}.npz",S128=d['S'][128].astype(np.float32),S32=d['S'][32].astype(np.float32),W128=np.array(d['W'][128],np.float32))
                F.write(json.dumps(R)+'\n'); F.flush()
            if nob%50==0: F.flush(); print(time.strftime('%H:%M:%S'),nob,'iz',len(dl),im,'st',st[:40],'zhivyh',len(Z),'GB',round(gb/1e9,1),'ostalos min',round((time.time()-t0)/60*(vg-gb)/max(gb,1e6),1),flush=True)
    print('KONEC',flush=True)
if __name__=='__main__': glav()
