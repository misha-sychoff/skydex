# N294 "Shchelki", versiya 2: korotkie shirokie impul'sy i periodicheskie mayaki s dispersiej oboih znakov, fajly 8.0001.h5 (Green Bank, L i S)
# python3 shchelk294b.py <spisok.json> <vyhod> <chitatelej> <nitej> [porog] [D] [podlozhit_na_fajl]
import sys,os,io,json,time,uuid,queue,threading,numpy as np,torch,torch.nn.functional as Fn
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from fdmt import FDMT,K
from scipy.special import gammainccinv,gammaincc,gammaln
UA={'User-Agent':'python-requests (citizen astronomy research)'}; SH='/dev/shm/m294/'
MASKI=[(1.1645,1.1885),(1.200,1.341),(1.559,1.6105),(1.616,1.6266),(2.300,2.361),(2.400,2.484)]; POL=[(1.10,1.90),(1.815,2.725)]
SHIR=(1,2,4,8,16,32,64,128); BLK=2048
def skachat(u,nit=6,kus=24<<20):
    import requests; from concurrent.futures import ThreadPoolExecutor
    s=requests.Session(); s.headers.update(UA); r=s.get(u,headers={'Range':'bytes=0-1'},timeout=60); n=int(r.headers['Content-Range'].split('/')[1]); b=bytearray(n)
    def g(a):
        for k in range(6):
            try:
                q=s.get(u,headers={'Range':'bytes=%d-%d'%(a,min(n,a+kus)-1)},timeout=120)
                if q.status_code==206 and len(q.content)==min(n,a+kus)-a: b[a:a+len(q.content)]=q.content; return True
            except Exception: pass
            time.sleep(1+2*k)
        return False
    with ThreadPoolExecutor(nit) as ex: ok=all(ex.map(g,range(0,n,kus)))
    return b if ok else None
def razobrat(b):
    import h5py,hdf5plugin
    with h5py.File(io.BytesIO(b),'r') as h:
        d=h['data']; hd={k:float(d.attrs[k]) for k in ('fch1','foff','tsamp','tstart')}; T=d.shape[0]; x=np.empty((T,d.shape[2]),np.uint8)
        for a in range(0,T,2048*16):
            q=d[a:a+2048*16,0,:]
            if q.dtype!=np.uint8: q=q.astype(np.int16); q[q<0]+=256; q=q.clip(0,255).astype(np.uint8)
            x[a:a+len(q)]=q
    return x,hd
def chtec(z):
    t0=time.time()
    try:
        b=skachat(z['url'],z.get('nit',6))
        if b is None: return z,None,None,'skach'
        t1=time.time(); n=len(b); x,hd=razobrat(b); del b; f=SH+uuid.uuid4().hex+'.npy'
        while len(os.listdir(SH))>6: time.sleep(.2)
        np.save(f,x); hd['sek']=(round(t1-t0,1),round(time.time()-t1,1)); hd['gb']=n/1e9; return z,f,hd,''
    except Exception as e: return z,None,None,repr(e)[:120]
class Poisk:
    def __init__(s,dev='cuda',D=512,por=7.5,DMP=3000.,DMM=3000.,per=True): s.dev,s.D,s.por,s.DMP,s.DMM,s.per=dev,D,por,DMP,DMM,per; s.pl={}; s.ft=torch.float16 if dev=='cuda' else torch.float32; s.t={}
    def plan(s,fk,df,ts):
        k=(round(float(fk[0]),4),len(fk))
        if k not in s.pl:
            P=[]; ds=1; F0=FDMT(fk,df,s.D,s.dev); P.append((1,F0,max(1,int(np.ceil(8.*K*F0.G/ts))))); F1=FDMT(fk,df,s.D,s.dev,s.D//2)
            while True:
                ds*=2
                if F1.dm(ts*ds)[0]>max(s.DMP,s.DMM): break
                P.append((ds,F1,0))
            s.pl[k]=P
        return s.pl[k]
    def chist(s,x,hd):
        dev=s.dev; T,nf=x.shape; f=(hd['fch1']+hd['foff']*np.arange(nf))/1e3; a,c=next(p for p in POL if p[0]<f.mean()<p[1]); i=np.argsort(f); i=i[(f[i]>a)&(f[i]<c)]; fk=f[i]; nk=len(i); nb=T//BLK; T=nb*BLK; ii=torch.from_numpy(i.copy()).to(dev); z=torch.empty(nk,T,dtype=s.ft,device=dev); m=torch.empty(nb,nk,device=dev); sd=torch.empty(nb,nk,device=dev); X=torch.from_numpy(x[:T])
        for q in range(0,nb,16): y=X[q*BLK:(q+16)*BLK].to(dev,non_blocking=True)[:,ii].float(); n=len(y)//BLK; y=y.reshape(n,BLK,nk); m[q:q+n]=y.mean(1); sd[q:q+n]=y.std(1)
        s0=sd.median(0).values; m0=m.median(0).values; r=s0/m0.clamp(min=.5); rl=torch.from_numpy(np.median(np.lib.stride_tricks.sliding_window_view(np.pad(r.cpu().numpy(),50,mode='reflect'),101),1)).to(dev); st=torch.tensor(np.any([(fk>p)&(fk<q) for p,q in MASKI],0),device=dev); bad=(s0<.35)|(r>1.5*rl)|(r<.6*rl)|st
        cel=(sd>1.4*s0)|(sd<.5*s0); sh=(cel&~bad).float().sum(1)/(~bad).float().sum().clamp(min=1); cel=torch.where((sh>.3)[:,None],sd>4*s0,cel); ok=~(cel|bad[None])
        pod=torch.cat([m[:1],m,m[-1:]]); W_=((torch.arange(BLK,device=dev)+.5)/BLK)[:,None]; b0=torch.empty(T,device=dev)
        for q in range(nb):
            y=X[q*BLK:(q+1)*BLK].to(dev,non_blocking=True)[:,ii].float(); a_=(pod[q]+pod[q+1])/2; c_=(pod[q+1]+pod[q+2])/2; mid=pod[q+1]; bl=torch.where(W_<.5,a_+(mid-a_)*2*W_,mid+(c_-mid)*(2*W_-1)); y=((y-bl)/s0.clamp(min=.35)).clamp(-8,8)*ok[q]; n=ok[q].float().sum().clamp(min=1); u=y.sum(1)/n; b0[q*BLK:(q+1)*BLK]=u*torch.sqrt(n); z[:,q*BLK:(q+1)*BLK]=((y-u[:,None])*ok[q]).T.to(s.ft)
        s.hor=~bad; return z,fk,b0,dict(kan=nk,horosh=int((~bad).sum()),kletok_ploh=round(float((cel&~bad).float().sum()/((~bad).float().sum()*nb).clamp(min=1)),4),T=T)
    def odin_znak(s,z,fk,df,ts,znak,SEG=1<<16):
        O=[]; PR=[]
        for ds,F,r0 in s.plan(fk,df,ts):
            zd=z
            if ds>1: T=z.shape[1]//ds*ds; zd=torch.cat([(z[a:a+256,:T].float().reshape(-1,T//ds,ds).sum(2)/np.sqrt(ds)).to(s.ft) for a in range(0,z.shape[0],256)])
            T=zd.shape[1]; dm=F.dm(ts*ds); lim=s.DMP if znak>0 else s.DMM; D=F.D; sg_=max(SEG,4*D); B=[]
            for a in range(0,max(1,T-D),sg_-D):
                y=zd[:,a:a+sg_]
                if y.shape[1]<2*D: break
                S=F(y).float()[r0:,D:]; d=dm[r0:]; S=S-S.mean(1,keepdim=True)
                if s.per:   # ryady dlya poiska perioda: kazhdaya chetvyortaya stroka, summa par otschyotov, srez na 4 sigma
                    q=S[::4]; n=q.shape[1]//2*2; q=q[:,:n].reshape(len(q),-1,2).sum(2); sg=q[:,::7].std(1,keepdim=True); B.append((q/sg.clamp(min=1e-6)).clamp(-4,4)); del q
                c=Fn.pad(torch.cumsum(S.double() if s.dev=='cpu' else S,1),(1,0)); best=torch.full_like(S,-9.); MS=[]
                for iw,w in enumerate(SHIR):
                    if ds>1 and w>32: break
                    if w>=S.shape[1]//8: break
                    v=(c[:,w:]-c[:,:-w]).float(); q=v[:,::max(1,v.shape[1]//5000)]; mu=q.mean(1,keepdim=True); sg=q.std(1,keepdim=True)
                    for _ in range(2): k=(abs(q-mu)<3.5*sg); n=k.sum(1,keepdim=True).clamp(min=8); mu=(q*k).sum(1,keepdim=True)/n; sg=torch.sqrt((((q-mu)**2)*k).sum(1,keepdim=True)/n)*1.0085
                    sg=sg.clamp(min=1e-6); MS.append((w,mu,sg)); v.sub_(mu).div_(sg); n=v.shape[1]; torch.maximum(best[:,:n],v,out=best[:,:n])
                k=torch.nonzero(best>s.por)
                if len(k): mx=Fn.max_pool2d(Fn.max_pool2d(best[None,None],(1,65),1,(0,32)),(33,1),1,(16,0))[0,0]; k=torch.nonzero((best>=mx)&(best>s.por)); del mx
                if len(k):
                    vk=best[k[:,0],k[:,1]]
                    if len(k)>600: j=torch.argsort(-vk)[:600]; k,vk=k[j],vk[j]
                    W8=torch.stack([torch.where(k[:,1]+w<c.shape[1],(c[k[:,0],(k[:,1]+w).clamp(max=c.shape[1]-1)]-c[k[:,0],k[:,1]]-mu[k[:,0],0])/sg[k[:,0],0],torch.full_like(vk,-99.)) for w,mu,sg in MS],1); wk=W8.argmax(1)
                    for (i,j),v_,w_ in zip(k.tolist(),vk.tolist(),wk.tolist()):
                        if d[i]<=lim: w=SHIR[w_]; O.append((v_,znak*float(d[i]),(a+D+j)*ds,w*ds,ds))
                del S,c,best
            if s.per and B: PR+=s.period(torch.cat(B,1),znak*dm[r0:][::4],ts*ds*2,ds,(znak,ds)); del B
        return O,F.G,PR
    def belit(s,A):
        # spektr moshchnosti [stroki, n] -> edinichnoe srednee: mediany po blokam rastushchej dliny
        n=A.shape[1]; e=[1]; 
        while e[-1]<n: e.append(min(n,e[-1]+max(24,int(e[-1]*.12)) if e[-1]<20000 else e[-1]+2400))
        O=torch.zeros_like(A); med=torch.stack([A[:,a:b].median(1).values for a,b in zip(e[:-1],e[1:])],1)/np.log(2)
        for q,(a,b) in enumerate(zip(e[:-1],e[1:])): O[:,a:b]=A[:,a:b]/med[:,q:q+1].clamp(min=1e-9)
        return O
    def nol(s,ds,n2):
        # spektr syrogo ryada DM=0 (do vychitaniya) na toj zhe setke chastot; maska korzin s pomehami
        if (0,ds) not in s.hr:
            q=s.b0[s.D*ds:s.D*ds+n2*2*ds]
            if len(q)<n2*2*ds: q=Fn.pad(q,(0,n2*2*ds-len(q)))
            q=q.reshape(-1,2*ds).sum(1); q=(q/q.std()).clamp(-4,4); q=torch.fft.rfft((q-q.mean())[None],dim=1); A=s.belit(q.real**2+q.imag**2).clamp(max=400.); m=A[0]>float(np.log(1e3*A.shape[1])); m=Fn.max_pool1d(m.float()[None,None],3,1,1)[0,0]>0; s.hr[(0,ds)]=(A,m)
        return s.hr[(0,ds)]
    def period(s,X,dm,ts,ds,kl,HM=(1,2,4,8,16),fmin=.3):
        # X [stroki DM, n]; kandidaty: -lg veroyatnosti (bez perebora), chastota, DM, garmonik, ds, vyrezany li pomehi DM=0
        n=X.shape[1]; n2=n//1024*1024
        if n2<8192: return []
        X=X[:,:n2]-X[:,:n2].mean(1,keepdim=True); A=[]
        for a in range(0,len(X),64): q=torch.fft.rfft(X[a:a+64].float(),dim=1); A.append(s.belit(q.real**2+q.imag**2))
        A=torch.cat(A).clamp(max=400.); _,mk=s.nol(ds,n2); s.hr[kl]=(A.half() if s.dev=='cuda' else A,n2,ts); nf=A.shape[1]; dfq=1e3/(n2*ts); i0=max(3,int(fmin/dfq)); trials=len(X)*nf*len(HM); O=[]; j=torch.arange(nf,device=X.device)
        for vr in (0,1):
            if vr:
                if not bool(mk.any()): break
                A=torch.where(mk[None],torch.ones((),device=A.device),A)
            C=[]
            for h in HM:
                S=torch.zeros_like(A)
                for k in range(1,h+1): S+=A[:,torch.div(j*k+h//2,h,rounding_mode='floor')]
                por=float(gammainccinv(h,1e-3/trials)); S[:,:i0*h]=0; m,r=S.max(0); w=torch.where(m>por)[0]
                if len(w)>2000: w=w[torch.argsort(-m[w])[:2000]]
                for q,v,rr in zip(w.tolist(),m[w].tolist(),r[w].tolist()): C.append((s.lp(h,v),q/h*dfq,float(dm[rr]),h))
            C.sort(key=lambda c:-c[0]); P=[]
            for lp,f,d,h in C:
                if any(min(abs(f/g*q-round(f/g*q)) for q in (1,2,3,4))*min(f,g)<4*dfq or min(abs(g/f*q-round(g/f*q)) for q in (1,2,3,4))*min(f,g)<4*dfq for _,g,*_r in P): continue
                P.append((round(lp,1),float(f),round(d,2),h,ds,vr))
                if len(P)>=8: break
            O+=P
        return O
    @staticmethod
    def lp(h,v): p=gammaincc(h,v); return float(-np.log10(p) if p>1e-290 else (v-(h-1)*np.log(v)+gammaln(h))/np.log(10))
    def summa(s,kl,f,h,vr,n2,ts):
        if kl not in s.hr: return -1.
        A=s.hr[kl][0]; mk=s.hr[(0,kl[1])][1]; j=int(round(f*h*n2*ts/1e3)); best=0.
        for jj in (j-1,j,j+1): v=sum((torch.ones(len(A),device=A.device) if vr and bool(mk[(jj*k+h//2)//h]) else A[:,(jj*k+h//2)//h].float()) for k in range(1,h+1)); best=max(best,float(v.max()))
        return round(s.lp(h,best),1)
    def __call__(s,x,hd,maks=24,maks0=6,predel=120):
        t0=time.time(); s.hr={}; ts=hd['tsamp']*1e3; df=abs(hd['foff'])/1e3; z,fk,b0,inf=s.chist(x,hd); s.b0=b0; T=z.shape[1]; O=[]; PR=[]; s.sync(); t1=time.time()
        for zn in (1,-1):
            o,G,pr=s.odin_znak(z if zn>0 else z.flip(1),fk,df,ts,zn); PR+=pr
            for sn,dm,t,w,ds in o:
                dl=K*abs(dm)*G/ts; fcn=(fk[0]+fk[-1])/2; do=K*abs(dm)*((fk[0]-df/2)**-2-fcn**-2)/ts; tn=t; tc=t-do
                if zn<0: tn=T-t-w; tc=T-(t-do)-w
                O.append(dict(sn=round(sn,2),dm=round(dm,2),t=int(tn),tc=int(tc),w=int(w),ds=ds,dl=int(dl)))
        s.sync(); t2=time.time(); O.sort(key=lambda q:-q['sn']); V=[]
        for q in O:
            if any((q['dm']>0)==(p['dm']>0) and abs(q['tc']-p['tc'])<max(120,p['w']*2,.12*p['dl']) for p in V): continue
            V.append(q)
            if len(V)>=predel: break
        PR=[(*p,*(s.summa(kl,p[1],p[3],p[5],*s.hr[(1 if p[2]>0 else -1,p[4])][1:]) for kl in ((0,p[4]),(-1 if p[2]>0 else 1,p[4])))) for p in PR]; PR.sort(key=lambda p:-p[0]); s.hr={}   # + ta zhe chastota pri DM=0 i na drugom znake
        inf['vsego']=len(O); inf['plyus']=sum(q['dm']>0 for q in O); inf['razn']=len(V)
        for q in V: q['rob']=s.rob(z,fk,df,ts,q)
        A=sorted(V,key=lambda q:-q['rob'])[:maks]; A+=[q for q in V if not any(q is p for p in A)][:maks0]; C=[s.vyrezka(z,b0,fk,df,ts,q) for q in A]; s.sync(); inf['sek']=[round(t1-t0,2),round(t2-t1,2),round(time.time()-t2,2)]
        return A,C,inf,PR
    def sync(s):
        if s.dev=='cuda': torch.cuda.synchronize()
    def geo(s,fk,df): 
        k=(round(float(fk[0]),4),len(fk))
        if k not in s.t: f=torch.tensor(fk,device=s.dev); nk=len(fk); s.t[k]=(f,fk[0]-df/2,fk[-1]+df/2,torch.arange(nk,device=s.dev)*64//nk)
        return s.t[k]
    def snyat(s,z,ts,q,sd,NB,b):
        T=z.shape[1]; n=NB*b; t0=q['t']+q['w']//2-n//2; i=(t0+torch.round(sd).long()[:,None]+torch.arange(n,device=s.dev)[None]); ok=(i>=0)&(i<T); v=torch.gather(z,1,i.clamp(0,T-1)).float()*ok; return v.reshape(z.shape[0],NB,b).sum(2)/np.sqrt(b)
    def rob(s,z,fk,df,ts,q,NF=64):
        f,flo,fhi,gr=s.geo(fk,df); w=q['w']; T=z.shape[1]; i=(q['t']+torch.round(K*q['dm']*(f**-2-flo**-2)/ts).long()[:,None]+torch.arange(w,device=s.dev)[None]); ok=(i>=0)&(i<T); v=(torch.gather(z,1,i.clamp(0,T-1)).float()*ok).sum(1)/np.sqrt(w); u=torch.zeros(NF,device=s.dev).index_add_(0,gr,v); n=torch.zeros(NF,device=s.dev).index_add_(0,gr,s.hor.float()); g=n>4; u=torch.sort(u[g]/torch.sqrt(n[g])).values; m=len(u); k=max(1,m//8); return round(float(u[k:m-k].sum()/np.sqrt(max(1,m-2*k))),2)
    def vyrezka(s,z,b0,fk,df,ts,q,NB=64,NF=64):
        dev=s.dev; T=z.shape[1]; f,flo,fhi,gr=s.geo(fk,df); b=max(1,q['w']//4); zs=lambda v: torch.zeros(NF,NB,device=dev).index_add_(0,gr,v); zad=lambda dm: K*dm*(f**-2-flo**-2)/ts; S=lambda sd: s.snyat(z,ts,q,sd,NB,b)
        v=S(zad(q['dm'])); ng=torch.zeros(NF,device=dev).index_add_(0,gr,s.hor.float()).clamp(min=1); FT=zs(v)/torch.sqrt(ng)[:,None]
        on=torch.zeros(NB,dtype=torch.bool,device=dev); h=max(1,round(q['w']/b/2)); on[NB//2-h:NB//2+h]=True; of=~on; of[NB//2-h-3:NB//2+h+3]=False
        def sn_(P): y=P.sum(0); return float((y[on].mean()-y[of].mean())/(y[of].std()+1e-6)*np.sqrt(float(on.sum())))
        pod=[round(sn_(FT[k*8:(k+1)*8]),1) for k in range(8)]; lin=zad(q['dm']); d0=float(lin[-1]); sl=d0*(f-flo)/(fhi-flo); FL=zs(S(sl)); a=max(0,q['tc']-q['dl']-4*q['w']-64); c=min(T,q['tc']+q['dl']+4*q['w']+64); y=b0[a:c]; s0=float(torch.clamp(b0,-5,5).std()); best=0.; cs=Fn.pad(torch.cumsum(y.double(),0),(1,0)); mb=float(b0.mean())
        for w_ in (1,2,4,8,16,32,64,128,256,512):
            if w_<len(y)//2: best=max(best,float(((cs[w_:]-cs[:-w_]).max()-w_*mb)/(s0*np.sqrt(w_))))
        G=float(flo**-2-fhi**-2); st=max(.02,2.*(q['w']+1)*ts/(K*G)/16); DT=torch.stack([S(zad(q['dm']+k*st)).sum(0) for k in range(-16,17)])/torch.sqrt(ng.sum())
        q.update(sn_kv=round(sn_(FT),1),sn_lin=round(sn_(FL),1),sn0=round(best,1),pod=pod,shag_dm=round(st,3)); return FT.clamp(-8,24).half().cpu().numpy(),DT.clamp(-20,60).half().cpu().numpy()
def podlozhit(x,hd,dm,t0,w,sn,fl=None,rng=None,prof=None):
    # impul's v syrye bajty do chistki; t0 - prihod na verhnem krae (dm>0) ili nizhnem (dm<0), otschyoty; sn - ozhidaemyj S/N po vsej horoshej polose; prof - ves po kanalam
    rng=rng or np.random.default_rng(0); T,nf=x.shape; f=(hd['fch1']+hd['foff']*np.arange(nf))/1e3; a,c=next(p for p in POL if p[0]<f.mean()<p[1]); g=(f>a)&(f<c)&~np.any([(f>p)&(f<q) for p,q in MASKI],0); f0=f[g].max() if dm>0 else f[g].min(); ts=hd['tsamp']*1e3; u=g&((f>fl[0])&(f<fl[1]) if fl else True); W=np.ones(nf) if prof is None else prof(f); A=sn/np.sqrt((W[u]**2).sum()*w); s=x[::37].astype(np.float32).std(0)
    for i in np.where(u)[0]:
        t=t0+K*dm*(f[i]**-2-f0**-2)/ts; k0=int(np.floor(t)); k=np.arange(k0,int(np.ceil(t+w))+1); k=k[(k>=0)&(k<T)]
        if len(k)==0: continue
        fr=np.clip(np.minimum(k+1,t+w)-np.maximum(k,t),0,1); d=A*W[i]*s[i]*fr; x[k,i]=np.clip(x[k,i]+np.floor(d+rng.random(len(k))),0,255)
    return x
def nabor(x,hd,rng,n):
    # n podlozhennyh impul'sov raznyh vidov
    T=len(x); ts=hd['tsamp']*1e3; L=[]; step=(T-20000)//n
    for k in range(n):
        dm=float(np.exp(rng.uniform(np.log(8),np.log(2500))))*(1 if rng.random()<.5 else -1); w=float(np.exp(rng.uniform(np.log(.6),np.log(90)))); sn=float(8+rng.exponential(7)); t0=2000+k*step+int(rng.integers(0,max(1,step-1000))); vid=rng.choice(['polnyj','gauss','myortsaniye']); f=(hd['fch1']+hd['foff']*np.arange(x.shape[1]))/1e3; a,c=next(p for p in POL if p[0]<f.mean()<p[1]); pr=None
        if vid=='gauss': f1=rng.uniform(a,c); sg=rng.uniform(.06,.3); pr=lambda q,f1=f1,sg=sg: np.exp(-(q-f1)**2/2/sg**2)
        elif vid=='myortsaniye': ph=rng.uniform(0,6.28,6); kk=rng.uniform(5,120,6); pr=lambda q,ph=ph,kk=kk: np.clip(1+sum(np.cos(q*b+p) for b,p in zip(kk,ph))/2.5,0,None)
        podlozhit(x,hd,dm,t0,w,sn,None,rng,pr); g=(f>a)&(f<c); f0=f[g].max() if dm>0 else f[g].min(); fcn=(f[g].min()+f[g].max())/2; L.append(dict(dm=round(dm,2),w=round(w,2),sn=round(sn,2),vid=str(vid),tc=int(t0+K*dm*(fcn**-2-f0**-2)/ts)))
    return L
if __name__=='__main__':
    from multiprocessing import get_context
    L=json.load(open(sys.argv[1])); vy=sys.argv[2]; P=int(sys.argv[3]); nit=int(sys.argv[4]); por=float(sys.argv[5]) if len(sys.argv)>5 else 7.5; D_=int(sys.argv[6]) if len(sys.argv)>6 else 512; NP=int(sys.argv[7]) if len(sys.argv)>7 else 0; os.makedirs(SH,exist_ok=True); os.makedirs(vy,exist_ok=True); [os.remove(SH+f) for f in os.listdir(SH)]
    got={l.split()[0] for l in open(vy+'/gotovo')} if os.path.exists(vy+'/gotovo') else set(); L=[dict(z,nit=nit) for z in L if str(z['id']) not in got]; G=open(vy+'/gotovo','a'); J=open(vy+'/sob.jsonl','a'); Q=queue.Queue(2); R=Poisk('cuda' if torch.cuda.is_available() else 'cpu',D=D_,por=por); rng=np.random.default_rng(int(time.time()))
    def zagr():
        with get_context('spawn').Pool(P,maxtasksperchild=60) as p:
            for r in p.imap_unordered(chtec,L): Q.put(r)
        Q.put(None)
    threading.Thread(target=zagr,daemon=True).start(); t0=time.time(); n=0; gb=0; tg=0; er=0; FTs=[]; DTs=[]; KL=[]; nf_=0
    def slit():
        global FTs,DTs,KL,nf_
        if FTs: nf_+=1; np.savez_compressed(f'{vy}/kus_{int(t0)}_{nf_}.npz',FT=np.stack(FTs),DT=np.stack(DTs),k=json.dumps(KL)); FTs=[]; DTs=[]; KL=[]
    while True:
        r=Q.get()
        if r is None or os.path.exists(vy+'/STOP'): break
        z,f,hd,e=r; n+=1
        if f is None: er+=1; G.write(str(z['id'])+' '+e.replace(' ','_')+'\n'); G.flush(); print('OSHIBKA',z['id'],e,flush=True); continue
        x=np.load(f); os.remove(f); t1=time.time()
        try:
            pod=nabor(x,hd,rng,NP) if NP else None; t1=time.time(); V,C,inf,PR=R(x,hd,*((60,6,240) if NP else ()))
            J.write(json.dumps(dict(id=z['id'],cel=z.get('cel'),mjd=hd['tstart'],fch1=hd['fch1'],**inf,sob=V,per=PR,**(dict(pod=pod) if NP else {})))+'\n'); J.flush()
            for k,(a,b) in enumerate(C): KL.append((z['id'],k)); FTs.append(a); DTs.append(b)
        except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); print('PAMYAT',z['id'],flush=True); er+=1
        except Exception as e: import traceback; traceback.print_exc(); er+=1
        G.write(str(z['id'])+'\n'); G.flush(); gb+=hd['gb']; tg+=time.time()-t1
        if len(FTs)>4000: slit()
        if n%10==0 or n<4: d=time.time()-t0; print(time.strftime('%H:%M:%S',time.gmtime()),n,'iz',len(L),'osh',er,'GB %.0f'%gb,'%.0f MB/s'%(gb*1e3/d),'karta %.1f s'%(tg/n),inf.get('sek'),'chitatel',hd['sek'],'ostalos ch %.1f'%(d/n*(len(L)-n)/3600),z.get('cel'),'sob',inf['vsego'],inf['plyus'],inf['razn'],'per',len(PR),PR[0] if PR else '',flush=True)
    slit(); print('KONEC',flush=True)
