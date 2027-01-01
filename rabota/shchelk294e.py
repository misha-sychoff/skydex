# N294 versiya e (2027-01-01): bystryj schyot na processore (numba) vmesto videokarty; zapis' szhata 4 otschyota x 4 kanala
import sys,os,json,time,uuid,threading,queue; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numba as nb; from numba import njit,prange
import shchelk294c as C; from shchelk294c import *; from shchelk294d import chtec_d,SHD,szhat
C.BLK=512
@njit(parallel=True,fastmath=True,cache=True)
def nachalo(x,ch,kk):
    n,T=len(ch),x.shape[1]; o=np.empty((n,T),np.float32)
    for r in prange(n):
        a=x[ch[r]]; q=o[r]; q[:]=a
        for k in range(1,kk[r]+1):
            for t in range(k,T): q[t]+=a[t-k]
    return o
@njit(parallel=True,fastmath=True,cache=True)
def uroven(cur,L,U,Sh,mk):
    n,T=len(L),cur.shape[1]; o=np.empty((n,T),np.float32)
    for r in prange(n):
        a=cur[L[r]]; q=o[r]
        if mk[r]==0: q[:]=a; continue
        b=cur[U[r]]; s=Sh[r]; q[:s]=a[:s]; aa=a[s:]; qq=q[s:]
        for t in range(T-s): qq[t]=aa[t]+b[t]
    return o
def fdmt(F,x):
    if not hasattr(F,'np_'): F.np_=(F.ch.numpy(),F.kk.numpy(),[(L.numpy(),U.numpy(),Sh.numpy(),mk.numpy()[:,0]) for L,U,Sh,mk,_,_ in F.lev])
    ch,kk,lev=F.np_; cur=nachalo(x,ch,kk)
    for L,U,Sh,mk in lev: cur=uroven(cur,L,U,Sh,mk)
    return cur
@njit(parallel=True,fastmath=True,cache=True)
def okna(S,W,por,MX):
    """S [stroki, vremya] -> luchshie okna: v kazhdoj stroke mestnye maksimumy (+-32) vyshe poroga; (stroka, t, znachenie, nomer shiriny)"""
    n,T=S.shape; kol=np.zeros(n,np.int64); Oi=np.empty((n,MX),np.int32); Ov=np.empty((n,MX),np.float32); Ow=np.empty((n,MX),np.int8)
    for r in prange(n):
        s=S[r]; m=0.
        for t in range(T): m+=s[t]
        m/=T; c=np.empty(T+1,np.float64); c[0]=0.
        for t in range(T): s[t]-=m; c[t+1]=c[t]+s[t]
        best=np.full(T,np.float32(-9.)); bw=np.zeros(T,np.int8)
        for iw in range(len(W)):
            w=W[iw]; N=T-w+1; st=max(1,N//5000); k=(N+st-1)//st; q=np.empty(k,np.float32)
            for i in range(k): q[i]=c[i*st+w]-c[i*st]
            mu=q.mean(); sg=q.std()
            for _ in range(2):
                a=0.; b=0.; kk=0
                for v in q:
                    if abs(v-mu)<3.5*sg: a+=v; kk+=1
                mu2=a/max(kk,8)
                for v in q:
                    if abs(v-mu)<3.5*sg: b+=(v-mu2)**2
                mu=mu2; sg=np.sqrt(b/max(kk,8))*1.0085
            i_=np.float32(1./max(sg,1e-6)); mu=np.float32(mu)
            for t in range(N):
                v=(np.float32(c[t+w]-c[t])-mu)*i_
                if v>best[t]: best[t]=v; bw[t]=iw
        k=0; t=0
        while t<T:
            if best[t]>por:
                v=best[t]; ok=True
                for u in range(max(0,t-32),min(T,t+33)):
                    if best[u]>v or (best[u]==v and u<t): ok=False; break
                if ok and k<MX: Oi[r,k]=t; Ov[r,k]=v; Ow[r,k]=bw[t]; k+=1
            t+=1
        kol[r]=k
    return kol,Oi,Ov,Ow
class PoiskN(Poisk):
    def odin_znak(s,z,fk,df,ts,znak,SEG=1<<16):
        O=[]; PR=[]; Z=z.numpy() if znak>0 else np.ascontiguousarray(z.numpy())
        for ds,F,r0 in s.plan(fk,df,ts):
            zd=Z
            if ds>1: T=Z.shape[1]//ds*ds; zd=(slozh(Z[:,:T],ds)/np.sqrt(ds)).astype(np.float32)
            T=zd.shape[1]; dm=F.dm(ts*ds); lim=s.DMP if znak>0 else s.DMM; D=F.D; sg_=max(SEG,4*D); B=[]; W=np.array([w for w in SHIR if not(ds>1 and w>32)])
            for a in range(0,max(1,T-D),sg_-D):
                y=zd[:,a:a+sg_]
                if y.shape[1]<2*D: break
                S=np.ascontiguousarray(fdmt(F,y)[r0:,D:]); d=dm[r0:]; Wk=W[W<S.shape[1]//8]
                if s.per: q=torch.from_numpy(S[::4]); q=q-q.mean(1,keepdim=True); n=q.shape[1]//2*2; q=q[:,:n].reshape(len(q),-1,2).sum(2); sg=q[:,::7].std(1,keepdim=True); B.append((q/sg.clamp(min=1e-6)).clamp(-4,4)); del q
                kol,Oi,Ov,Ow=okna(S,Wk,s.por,400); rr=np.repeat(np.arange(len(kol)),kol); m=np.arange(Oi.shape[1])[None]<kol[:,None]; tt,vv,ww=Oi[m],Ov[m],Ow[m]; o=np.argsort(-vv)[:6000]; rr,tt,vv,ww=rr[o],tt[o],vv[o],ww[o]; zh=np.ones(len(o),bool)
                for i in range(len(o)):
                    if zh[i]: q=(abs(rr[i+1:]-rr[i])<=16)&(abs(tt[i+1:]-tt[i])<=32); zh[i+1:][q]=False
                for i in np.flatnonzero(zh)[:600]:
                    if d[rr[i]]<=lim: w=int(Wk[ww[i]]); O.append((float(vv[i]),znak*float(d[rr[i]]),(a+D+int(tt[i]))*ds,w*ds,ds))
                del S
            if s.per and B: PR+=s.period(torch.cat(B,1),znak*dm[r0:][::4],ts*ds*2,ds,(znak,ds)); del B
        return O,F.G,PR
@njit(parallel=True,fastmath=True,cache=True)
def slozh(Z,ds):
    n,T=Z.shape; o=np.zeros((n,T//ds),np.float32)
    for i in prange(n):
        for t in range(T//ds):
            v=np.float32(0)
            for k in range(ds): v+=Z[i,t*ds+k]
            o[i,t]=v
    return o
if __name__=='__main__':
    from multiprocessing import get_context
    L=json.load(open(sys.argv[1])); vy=sys.argv[2]; P=int(sys.argv[3]); nit=int(sys.argv[4]); por=float(sys.argv[5]); D_=int(sys.argv[6]); k0,kn=int(sys.argv[7]),int(sys.argv[8]); os.makedirs(SHD,exist_ok=True); os.makedirs(vy,exist_ok=True); torch.set_num_threads(int(os.environ.get('NIT','4')))
    got={l.split()[0] for l in open(vy+'/gotovo')} if os.path.exists(vy+'/gotovo') else set(); L=[dict(z,nit=nit) for z in L[k0::kn] if str(z['id']) not in got]; G=open(vy+'/gotovo','a'); J=open(vy+'/sob.jsonl','a'); Q=queue.Queue(2); R=PoiskN('cpu',D=D_,por=por); nb.set_num_threads(int(os.environ.get('NUM','8')))
    def zagr():
        with get_context('spawn').Pool(P,maxtasksperchild=40) as p:
            for r in p.imap_unordered(chtec_d,L): Q.put(r)
        Q.put(None)
    threading.Thread(target=zagr,daemon=True).start(); t0=time.time(); n=0; gb=0; tg=0; er=0; FTs=[]; DTs=[]; KL=[]; nk_=0
    def slit():
        global FTs,DTs,KL,nk_
        if FTs: nk_+=1; np.savez_compressed(f'{vy}/kus_{int(t0)}_{nk_}.npz',FT=np.stack(FTs),DT=np.stack(DTs),k=json.dumps(KL)); FTs=[]; DTs=[]; KL=[]
    while True:
        r=Q.get()
        if r is None or os.path.exists(vy+'/STOP'): break
        z,f,hd,e=r; n+=1
        if f is None: er+=1; G.write(str(z['id'])+' '+e.replace(' ','_')+'\n'); G.flush(); print('OSHIBKA',z['id'],e,flush=True); continue
        x=np.load(f); os.remove(f); t1=time.time()
        try:
            V,Cc,inf,PR=R(x,hd); J.write(json.dumps(dict(id=z['id'],cel=z.get('cel'),mjd=hd['tstart'],fch1=hd['fch1'],**inf,sob=V,per=PR))+'\n'); J.flush()
            for k,(a,b) in enumerate(Cc): KL.append((z['id'],k)); FTs.append(a); DTs.append(b)
        except Exception as e: import traceback; traceback.print_exc(); er+=1
        G.write(str(z['id'])+'\n'); G.flush(); gb+=hd['gb']; tg+=time.time()-t1
        if len(FTs)>4000: slit()
        if n%10==0 or n<6: d=time.time()-t0; print(time.strftime('%H:%M:%S',time.gmtime()),n,'iz',len(L),'osh',er,'GB %.0f'%gb,'%.0f MB/s'%(gb*1e3/d),'schet %.1f s'%(tg/n),inf.get('sek'),'chitatel',hd['sek'],'ostalos ch %.1f'%(d/n*(len(L)-n)/3600),z.get('cel'),'sob',inf['vsego'],inf['plyus'],inf['razn'],[(q['sn'],q['dm']) for q in V[:2]],'per',PR[0] if PR else '',flush=True)
    slit(); print('KONEC',flush=True)
