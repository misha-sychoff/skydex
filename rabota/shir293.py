
# N293: shirokie signaly v srednih zapisyah Breakthrough Listen. pravilo v prereg.md
import numpy as np, h5py, hdf5plugin, requests, io, json, sys, os, time, threading, queue
from numba import njit, prange
UA={'User-Agent':'python-requests (citizen astronomy research)'}
NF=1024; W_A=[1,2,4,8,16,32,64,128,256,512]; TAU=[1,4,16,64]; W_B=[1,8,64,512]
def kachat(u,n=7):
    for k in range(n):
        try:
            r=requests.get(u,headers=UA,timeout=(20,300))
            if r.status_code==200 and len(r.content)==int(r.headers['Content-Length']): return r.content
            if r.status_code in (403,404): return None
        except Exception as e: pass
        time.sleep(4*(k+1))
    return None
def chitat(b):
    f=h5py.File(io.BytesIO(b),'r'); d=f['data']; X=d[:,0,:].astype(np.float32); a=d.attrs
    return X,dict(fch1=float(a['fch1']),foff=float(a['foff']),ts=float(a['tsamp']),t0=float(a['tstart']))
@njit(parallel=True,fastmath=True,cache=True)
def srednie(X):
    T,N=X.shape; mn=np.empty(N,np.float32); md=np.empty(N,np.float32); nb=N//NF
    for b in prange(nb):
        buf=np.empty((NF,T),np.float32)
        for t in range(T):
            for j in range(NF): buf[j,t]=X[t,b*NF+j]
        for j in range(NF):
            s=0.
            for t in range(T): s+=buf[j,t]
            mn[b*NF+j]=s/T; md[b*NF+j]=np.median(buf[j])
    return mn,md
def forma(a):
    n=len(a)//NF; A=a.reshape(n,NF).astype(np.float64).copy(); A[A<=0]=np.nan; k=np.r_[60:500,525:964]; G=np.nanmedian(A[:,k],1); S=np.nanmedian(A/G[:,None],0); E=A/G[:,None]/S-1; E[:,510:515]=np.nan; bad=~np.isfinite(E); E[bad]=0; return E.ravel(),(~bad).ravel(),G,S
def boks(E,m,w,sh):
    c=np.r_[0,np.cumsum(E*m)]; n=np.r_[0,np.cumsum(m.astype(float))]; i=np.arange(0,len(E)-w+1,sh); q=n[i+w]-n[i]; return i,np.where(q>0,(c[i+w]-c[i])/np.maximum(q,1),0),q
def mad_lok(v,k,p):
    # robastnyj razbros po blokam dlinoj p (pozicij), sglazhennyj po trem blokam
    n=len(v)//p; B=v[:n*p].reshape(n,p); s=1.4826*np.median(np.abs(B-np.median(B,1)[:,None]),1); s=np.median(np.stack([np.r_[s[:1],s[:-1]],s,np.r_[s[1:],s[-1:]]]),0); return np.r_[np.repeat(s,p),np.full(len(v)-n*p,s[-1])]
@njit(parallel=True,fastmath=True,cache=True)
def perem(X,md,s0,taus,ws):
    # maksimum po vremeni znachimosti kletok; vyhod: [n_tau,n_w,N]
    T,N=X.shape; nb=N//NF; out=np.zeros((len(taus),len(ws),N),np.float32); arg=np.zeros((len(taus),len(ws),N),np.int16)
    for b in prange(nb):
        R=np.zeros((T,NF),np.float32); g=np.empty(NF,np.float32); ok=np.ones(NF,np.bool_)
        for j in range(NF):
            if md[b*NF+j]<=0 or (j>=510 and j<515): ok[j]=False
        for t in range(T):
            for j in range(NF): R[t,j]=X[t,b*NF+j]/md[b*NF+j]-1 if ok[j] else 0.
            for j in range(NF): g[j]=R[t,j]
            m=np.median(g[60:964])
            for j in range(NF):
                if ok[j]: R[t,j]-=m
        for iw in range(len(ws)):
            w=ws[iw]; nw=NF//w; S=np.zeros((T,nw),np.float32); q=np.zeros(nw,np.float32)
            for k in range(nw):
                for j in range(k*w,k*w+w):
                    if ok[j]: q[k]+=1
            for t in range(T):
                for k in range(nw):
                    s=0.
                    for j in range(k*w,k*w+w): s+=R[t,j]
                    S[t,k]=s/max(q[k],1)
            for it in range(len(taus)):
                ta=taus[it]; nt=T//ta; Q=np.empty((nt,nw),np.float32)
                for i in range(nt):
                    for k in range(nw):
                        s=0.
                        for t in range(i*ta,i*ta+ta): s+=S[t,k]
                        Q[i,k]=s/ta
                sh=max(1,(nt*nw)//20000); fl=np.abs(Q.ravel()[::sh]); sr=1.4826*np.median(fl)
                for k in range(nw):
                    if q[k]<w*.5: continue
                    sg=max(sr,s0/np.sqrt(ta*q[k])); mx=-1e9; am=0
                    for i in range(nt):
                        if Q[i,k]>mx: mx=Q[i,k]; am=i
                    z=mx/sg
                    out[it,iw,b*NF+k]=z; arg[it,iw,b*NF+k]=am*ta
    return out,arg
def shir_v(Gs):
    # ochen shirokie: urovni grubyh kanalov otnositelno sosednih priciov
    L=np.log(np.maximum(Gs,1e-9)); O=[]
    for mode,(A,refs) in {1:((0,2,4),((1,),(1,3),(3,5))),-1:((1,3,5),((0,2),(2,4),(4,)))}.items():
        D=[]
        for a,r in zip(A,refs):
            d=L[a]-np.mean([L[x] for x in r],0); n=len(d); med=np.array([np.median(d[max(0,i-16):i+17]) for i in range(n)]); d=d-med; D.append(d)
        D=np.array(D); n=D.shape[1]
        for w in (1,2,4,8):
            k=np.ones(w)/w; Z=[]; V=[]
            for d in D:
                v=np.convolve(d,k,'valid'); s=np.array([1.4826*np.median(np.abs(v[max(0,i-32):i+33])) for i in range(len(v))]); V.append(v); Z.append(v/np.maximum(s,3e-4))
            Z=np.array(Z); V=np.array(V); mn=Z.min(0)
            for i in np.where(mn>=6)[0]: O.append((mode,'V',int(i),int(w),0,float(mn[i]),[round(float(x),5) for x in V[:,i]],[round(float(x),1) for x in Z[:,i]]))
    return O
def seans(Xs,at,porA=6.,porB=9.,porT=5.5):
    fch,fo,ts=at['fch1'],at['foff'],at['ts']; N=Xs[0].shape[1]; T=min(x.shape[0] for x in Xs); s0=1/np.sqrt(2*abs(fo)*1e6*ts); sA=s0/np.sqrt(T); Ev=[]; ON=(0,2,4); OF=(1,3,5); chast=lambda i,w: fch+fo*(i+w/2-.5)
    MM=[srednie(x) for x in Xs]; FF=[forma(m[0]) for m in MM]
    for w in W_A:
        sh=max(1,w//2); V=[]
        for E,m,G,Sh in FF: i,v,q=boks(E,m,w,sh); V.append(np.where(q<w*.5,0,v))
        V=np.array(V); p=max(64,NF//sh); sT=sA/np.sqrt(np.maximum(q,1)); xor=q>=w*.5
        for mode,A,B in ((1,ON,OF),(-1,OF,ON)):
            M0=V[list(B)].mean(0); D=V[list(A)]-M0; Sg=np.array([np.maximum(mad_lok(d,w,p),sT*1.155) for d in D]); Z=D/Sg; mz=Z.min(0); md=D.min(0); raz=np.abs(V[list(B)]-M0).max(0)
            ok=xor&(mz>=porA)&(raz<=np.maximum(.25*md,3*sT))&(md>=.5*np.abs(M0))
            for k in np.where(ok)[0]: Ev.append((mode,'A',int(i[k]),w,0,float(mz[k]),[round(float(x),5) for x in V[:,k]],[round(float(x),1) for x in (V[:,k]-M0[k])/Sg.mean(0)[k]]))
    PB=[perem(x,m[1],s0,np.array(TAU),np.array(W_B)) for x,m in zip(Xs,MM)]
    for it,ta in enumerate(TAU):
        for iw,w in enumerate(W_B):
            nw=NF//w; Z=np.array([p[0][it,iw].reshape(-1,NF)[:,:nw].ravel() for p in PB]); 
            for mode,A,B in ((1,ON,OF),(-1,OF,ON)):
                so=np.sort(Z[list(A)],0); ok=(so[1]>=porB)&(Z[list(B)].max(0)<=porT)
                for k in np.where(ok)[0]: b,j=divmod(int(k),nw); Ev.append((mode,'B',b*NF+j*w,w,ta,float(so[1][k]),[0]*6,[round(float(x),1) for x in Z[:,k]]))
    for e in shir_v(np.array([f[2] for f in FF])): Ev.append((e[0],'V',e[2]*NF,e[3]*NF,0,e[5],e[6],e[7]))
    O=[dict(m=e[0],t=e[1],f=round(chast(e[2],e[3]),4),i=e[2],w=e[3],tau=e[4],z=round(e[5],1),v=e[6],zz=e[7]) for e in Ev]
    # skleika: luchshee sobytie na 0.25 MGc dlya kazhdogo vida i rezhima
    B={}
    for e in O:
        k=(e['m'],e['t'],int(e['f']*4)); 
        if k not in B or e['z']>B[k]['z']: B[k]=e
    return list(B.values()),FF,len(O)
def kusok(Xs,FF,e,nf=128,tb=4):
    N=Xs[0].shape[1]; b=max(1,e['w']//8); c=e['i']+e['w']//2; a=c-nf*b//2; K=[]
    for X,(E,m,G,S) in zip(Xs,FF):
        T=X.shape[0]//tb; i=np.arange(a,a+nf*b); g=(i>=0)&(i<N); j=np.clip(i,0,N-1); y=X[:T*tb][:,j]/(np.repeat(G,NF)[j]*np.tile(S,N//NF)[j]).astype(np.float32)-1; y[:,~g|~m[j]]=0; y=y.reshape(T,tb,-1).mean(1).reshape(T,nf,b).mean(2); K.append(y[:69] if T>=69 else np.pad(y,((0,69-T),(0,0))))
    K=np.array(K); s=1.4826*np.median(np.abs(K-np.median(K)))+1e-6; return np.clip(K/s*12+64,0,255).astype(np.uint8),float(s)
def cep(spisok,vyh,dolya,vsego,potokov=3,kus=24):
    C=json.load(open(spisok)); C=[c for i,c in enumerate(C) if i%vsego==dolya]; got=set()
    if os.path.exists(vyh+'.jsonl'): got={json.loads(l)['id'] for l in open(vyh+'.jsonl')}
    C=[c for c in C if c['id'] not in got]; Q=queue.Queue(maxsize=2); F=open(vyh+'.jsonl','a'); occ=np.zeros(60000,np.float32); nocc=0
    def podacha():
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(potokov) as ex:
            for c in C:
                b=list(ex.map(kachat,c['url'])); Q.put((c,b))
        Q.put(None)
    threading.Thread(target=podacha,daemon=True).start(); n=0; t0=time.time(); gb=0
    while True:
        tw=time.time(); q=Q.get(); tw=time.time()-tw
        if q is None: break
        c,b=q; n+=1
        try:
            if any(x is None for x in b): F.write(json.dumps(dict(id=c['id'],osh='net fajla'))+'\n'); F.flush(); continue
            gb+=sum(map(len,b))/1e9; ts=time.time(); R=[chitat(x) for x in b]; del b,q; T=min(r[0].shape[0] for r in R); Nn={r[0].shape[1] for r in R}
            if len(Nn)>1 or T<64 or max(abs(r[1]['fch1']-R[0][1]['fch1']) for r in R)>1e-3: F.write(json.dumps(dict(id=c['id'],osh='raznye %s T %d'%(Nn,T)))+'\n'); F.flush(); continue
            Xs=[r[0][:T] for r in R]; at=R[0][1]; Ev,FF,nv=seans(Xs,at); 
            for e in Ev: e['o']=float(occ[int(e['f']*4)]/max(nocc,1))
            K=[];KI=[]
            for mode in (1,-1):
                z=sorted([e for e in Ev if e['m']==mode and e['t']!='V'],key=lambda e:(round(e['o'],2),-e['z']))[:kus]
                for e in z: k,s=kusok(Xs,FF,e); e['ks']=round(s,6); e['kn']=len(K); K.append(k)
            np.save(vyh+'_sp/%08d.npy'%c['id'],np.array([f[0] for f in FF]).clip(-60000,60000).astype(np.float16))
            if K: np.savez_compressed(vyh+'_kus/%08d.npz'%c['id'],K=np.array(K))
            for u in {int(e['f']*4) for e in Ev}: occ[u]+=1
            nocc+=1; F.write(json.dumps(dict(id=c['id'],cel=c['cel'],ses=c['ses'],d=c['d'],s=c['s'],T=T,N=int(Xs[0].shape[1]),fch1=at['fch1'],nv=nv,ev=Ev))+'\n'); F.flush()
            print(time.strftime('%H:%M:%S'),n,'iz',len(C),c['cel'],'%.0f MGc'%at['fch1'],'sob na/mimo',sum(e['m']==1 for e in Ev),sum(e['m']==-1 for e in Ev),'schet %.1f s zhdal %.1f s'%(time.time()-ts,tw),'GB %.0f'%gb,'min na seans %.2f ostalos ch %.1f'%((time.time()-t0)/60/n,(time.time()-t0)/n*(len(C)-n)/3600),flush=True)
            del Xs,R,FF
        except Exception as ex: import traceback; traceback.print_exc(); F.write(json.dumps(dict(id=c['id'],osh=repr(ex)[:200]))+'\n'); F.flush()
    print('KONEC',flush=True)
if __name__=='__main__':
    v=sys.argv[2]; os.makedirs(v+'_kus',exist_ok=True); os.makedirs(v+'_sp',exist_ok=True); cep(sys.argv[1],v,int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
