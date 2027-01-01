# N337 tih337.py <nachalo YYYY-MM-DD> <konec> <shag dnej> <sdvig> <processov> : tihaya kopiya. Sutochnye CTIME Fermi GBM (12 NaI, 27-295 keV, 0.256 s) -> dlya kazhdogo klyucha (vspleska) soglasovannyj fil'tr s vesami detektorov po ego mestu
import numpy as np,requests,re,sys,os,io,time,json,lzma,datetime as DT,warnings; from multiprocessing import get_context; from multiprocessing.pool import ThreadPool; warnings.filterwarnings('ignore')
B='https://nasa-heasarc.s3.amazonaws.com/'; UA={'User-Agent':'python-requests (citizen astronomy research)'}; O='/content/tih/'; BIN=.256; NT=340200; UZ=63; NU=NT//UZ; SHM='/dev/shm/tih/'
AZ=np.array([45.9,45.1,58.4,314.9,303.2,3.4,224.9,224.6,236.6,135.2,123.7,183.7]); ZE=np.array([20.6,45.3,90.2,45.2,90.3,89.8,20.4,46.2,90.0,45.6,90.4,90.3])
ND=np.stack([np.sin(np.radians(ZE))*np.cos(np.radians(AZ)),np.sin(np.radians(ZE))*np.sin(np.radians(AZ)),np.cos(np.radians(ZE))],1)
_S=None
def S():
    global _S
    if _S is None: _S=requests.Session(); _S.headers.update(UA); _S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=20,max_retries=3))
    return _S
def vz(k):
    for p in range(4):
        try:
            r=S().get(B+k,timeout=120)
            if r.status_code==200: return r.content
            if r.status_code==404: return None
        except Exception: pass
        time.sleep(1+2*p)
KT={'D':'>f8','E':'>f4','J':'>i4','I':'>i2','K':'>i8','B':'u1','L':'u1'}
def tablica(b,nm):
    """binarnaya tablica s imenem nm -> strukturnyj massiv i shapka"""
    p=0
    while p+2880<=len(b):
        h={}; e=False
        while not e:
            s=b[p:p+2880].decode('latin1')
            for i in range(0,2880,80):
                c=s[i:i+80]
                if c[:8]=='END     ': e=True; break
                if c[8:10]=='= ': v=c[10:]; h[c[:8].strip()]=(v.split("'")[1] if v.lstrip().startswith("'") else v.split('/')[0]).strip()
            p+=2880
        z=0
        if int(h.get('NAXIS',0)): z=abs(int(h['BITPIX']))//8*int(np.prod([int(h[f'NAXIS{k}']) for k in range(1,int(h['NAXIS'])+1)]))+int(h.get('PCOUNT',0) or 0)
        if h.get('EXTNAME')==nm:
            T=[]
            for k in range(1,int(h['TFIELDS'])+1): f=h[f'TFORM{k}']; n=int(''.join(x for x in f if x.isdigit()) or 1); t=[x for x in f if x.isalpha()][0]; T.append((h[f'TTYPE{k}'],f'S{n}') if t=='A' else (h[f'TTYPE{k}'],KT[t]) if n==1 else (h[f'TTYPE{k}'],KT[t],(n,)))
            return np.frombuffer(b,np.dtype(T),int(h['NAXIS2']),p),h
        p+=-(-z//2880)*2880
    return None,None
def sutki(dd):
    """-> fajl v /dev/shm: cnt uint16 [12,3,NT], eks [12,NT] float16, kvaterniony i mesto v uzlah"""
    d=DT.date.fromisoformat(dd); pr=f'fermi/data/gbm/daily/{d.year}/{d.month:02d}/{d.day:02d}/current/'
    try:
        r=S().get(B,params={'list-type':'2','prefix':pr+'glg_','max-keys':'1000'},timeout=60).text; K=sorted(re.findall(r'<Key>([^<]+)</Key>',r)); F=[[k for k in K if f'glg_ctime_n{c}_' in k] for c in '0123456789ab']; H=[k for k in K if 'glg_poshist_all' in k]
        if not H or sum(len(f)>0 for f in F)<8: return dd,None,'net fajlov'
        tp=ThreadPool(7); R=tp.map(lambda k:vz(k) if k else None,[f[-1] if f else None for f in F]+[H[-1]]); tp.close(); by=sum(len(x) for x in R if x)
        a,_=tablica(R[12],'GLAST POS HIST'); tq=a['SCLK_UTC'].astype('f8'); T=[tablica(x,'SPECTRUM') if x else (None,None) for x in R[:12]]; tz=lambda h:float([h.get(f'TZERO{x}',0) or 0 for x in range(1,int(h['TFIELDS'])+1) if h[f'TTYPE{x}']=='TIME'][0]); t0=min(float(q[0]['TIME'][0])+tz(q[1]) for q in T if q[0] is not None); t0=np.floor(t0/BIN)*BIN-BIN; cnt=np.zeros((12,5,NT),np.uint16); ex=np.zeros((12,NT),np.float16)
        for i,(s,h) in enumerate(T):
            if s is None: continue
            j=((s['TIME'].astype('f8')+tz(h)+1e-4-t0)/BIN).astype(np.int64); ok=(j>=0)&(j<NT)&(s['EXPOSURE']>0); j=j[ok]; k=[x for x in range(1,int(h['TFIELDS'])+1) if h[f'TTYPE{x}']=='COUNTS'][0]; o=float(h.get(f'TZERO{k}',0) or 0); c=s['COUNTS'][ok]
            for q in range(5): cnt[i,q]=np.minimum(np.bincount(j,c[:,1+q].astype('f8')+o,minlength=NT),65535).astype(np.uint16)
            ex[i]=np.bincount(j,s['EXPOSURE'][ok].astype('f8'),minlength=NT)
        tu=t0+(np.arange(NU)+.5)*UZ*BIN; i=np.clip(np.searchsorted(tq,tu),0,len(tq)-1); Q=np.stack([a[f'QSJ_{k}'][i].astype('f8') for k in range(1,5)],1); X=np.stack([a[f'POS_{k}'][i].astype('f8') for k in 'XYZ'],1); dt=np.abs(tq[i]-tu); f=f'{SHM}{dd}.npz'; np.savez(f,cnt=cnt,ex=ex,Q=Q,X=X,dt=dt,t0=t0); return dd,f,by
    except Exception as e: return dd,None,repr(e)[:200]
def osi(Q):
    """kvaternion (skalyar poslednij) -> matrica [n,3,3]: stolbcy = osi apparata v J2000"""
    a,b,c,d=Q.T; M=np.empty((len(Q),3,3)); M[:,0,0]=a*a-b*b-c*c+d*d; M[:,1,0]=2*(a*b+d*c); M[:,2,0]=2*(a*c-d*b); M[:,0,1]=2*(a*b-d*c); M[:,1,1]=-a*a+b*b-c*c+d*d; M[:,2,1]=2*(b*c+d*a); M[:,0,2]=2*(a*c+d*b); M[:,1,2]=2*(b*c-d*a); M[:,2,2]=-a*a-b*b+c*c+d*d; return M
NF=345600
class Poisk:
    def __init__(s,fk,snmin=25,gb=None):
        import cupy as cp; s.cp=cp; z=np.load(io.BytesIO(lzma.decompress(open(fk,'rb').read()))); L=z['L']; a=np.r_[0,np.cumsum(L)]; s.f=z['f']; s.n=len(L); s.z={k:z[k] for k in ('gb','tr','t0','ra','de','er','Q','pk','sn')}; U=np.radians(np.c_[s.z['ra'],s.z['de']]); s.U=np.stack([np.cos(U[:,1])*np.cos(U[:,0]),np.cos(U[:,1])*np.sin(U[:,0]),np.sin(U[:,1])],1); s.U[~np.isfinite(s.U).all(1)]=0
        w=(np.arange(NF//2+1))/NF; D=lambda W:np.sinc(W*w)/np.sinc(w); H=1-(4*D(391)-D(783))/3; s.FT=cp.empty((s.n,NF//2+1),cp.complex64); s.wc=np.zeros((s.n,3),np.float32); s.c0=np.zeros(s.n,int); s.L=L
        for i0 in range(0,s.n,128):
            X=np.zeros((min(128,s.n-i0),NF),np.float32)
            for j in range(len(X)):
                i=i0+j; T=z['T'][a[i]:a[i+1]].astype(np.float32)*z['mx'][i]/127; e=(T**2).sum(0); u,sv,vt=np.linalg.svd(T,full_matrices=False); v=vt[0]*np.sign(vt[0].sum()+1e-9); s.wc[i]=v; x=T@v; s.c0[i]=int(np.round((x**2*np.arange(len(x))).sum()/(x**2).sum())); X[j,:len(x)]=x; X[j]=np.roll(X[j],-s.c0[i])
            F=cp.fft.rfft(cp.asarray(X),axis=1)*cp.asarray(H.astype(np.float32))[None]; nr=cp.sqrt((2*(F.real**2+F.imag**2).sum(1)-F[:,0].real**2)/NF); s.FT[i0:i0+len(X)]=F/nr[:,None]
        s.BL=8; s.nb=NT//s.BL; from cupyx.scipy.special import erfinv; s.ei=erfinv
    def fon(s,cnt,ex):
        cp=s.cp; n=cp.asarray(cnt).astype(cp.float32); e=cp.asarray(ex).astype(cp.float32); m=(e>.15).astype(cp.float32); m0=m[:,None]; n=n*m0
        def sr(a,W):
            c=cp.cumsum(a.astype(cp.float64),axis=-1); c=cp.concatenate([cp.zeros(c.shape[:-1]+(1,)),c],-1); i=cp.arange(NT); lo=cp.maximum(i-W//2,0); hi=cp.minimum(i+W//2+1,NT); return (c[...,hi]-c[...,lo]).astype(cp.float32)
        m4=sr(m,401)[:,None]+1e-3; b=sr(n,401)/m4; k=cp.minimum(n,b+4*cp.sqrt(b)+2)*m0; m7=sr(m,391)[:,None]; m15=sr(m,783)[:,None]; b7=sr(k,391)/(m7+1e-3); b15=sr(k,783)/(m15+1e-3); good=(m7>380)&(m15>760); b=cp.where(good,(4*b7-b15)/3,b7); good=good&(b>.5); b=cp.maximum(b,.5); z=cp.clip((n-b)/cp.sqrt(b),-5,9)*m0*good; return z
    def vesa(s,Q,X,dt):
        cp=s.cp; M=osi(Q); nd=cp.asarray(np.einsum('nij,dj->ndi',M,ND).astype(np.float32)); U=cp.asarray(s.U.astype(np.float32)); c=cp.einsum('ndi,ki->nkd',nd,U); a=cp.where(c>.1,cp.maximum(c,.1)**.85,0.); nad=cp.asarray((-X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1)).astype(np.float32)); oc=(nad@U.T)>float(np.cos(np.radians(68.))); a=a*(~oc)[:,:,None]; a[cp.asarray(dt>30)]=0; nr=cp.sqrt((a**2).sum(2,keepdims=True)); return cp.where(nr>0,a/cp.maximum(nr,1e-9),0).astype(cp.float32),oc
    def den(s,d,par=192):
        """-> blok-maksimumy [n,nb] (float16), po 8 binov; vremya = centr klyucha"""
        cp=s.cp; z=s.fon(d['cnt'][:,1:4],d['ex']); A,oc=s.vesa(d['Q'],d['X'],d['dt']); zz=z.reshape(36,NU,UZ).transpose(1,0,2); wc=cp.asarray(s.wc); M=cp.zeros((s.n,s.nb),cp.float16)
        for i0 in range(0,s.n,par):
            i1=min(s.n,i0+par); W=(A[:,i0:i1,:,None]*wc[i0:i1][None,:,None,:]).reshape(NU,i1-i0,36); y=cp.matmul(W,zz).transpose(1,0,2).reshape(i1-i0,NT); F=cp.fft.rfft(y,n=NF,axis=1); del y,W; F*=cp.conj(s.FT[i0:i1]); S_=cp.fft.irfft(F,n=NF,axis=1)[:,:s.nb*s.BL]; del F
            q=cp.abs(S_); ok=(q>1e-3).sum(1); f=((q<.6745)&(q>1e-3)).sum(1)/cp.maximum(ok,1); del q; sg=.6745/(np.sqrt(2)*s.ei(cp.clip(f,.02,.98))); S_/=cp.maximum(sg,1.).astype(cp.float32)[:,None]; M[i0:i1]=S_.reshape(i1-i0,s.nb,s.BL).max(2).astype(cp.float16); del S_
        return M,oc
def sobytiya(cp,M,por=7.5,okno=8,raz=16):
    """obshchie sobytiya sutok: maksimum po vsem klyucham > por; dlya kazhdogo vektor luchshih sil vseh klyuchej v +-okno blokov"""
    e=cp.asnumpy(M.max(0).astype(cp.float32)); u=[]; y=e.copy()
    while len(u)<200:
        j=int(y.argmax())
        if y[j]<por: break
        u.append(j); y[max(0,j-raz):j+raz+1]=0
    V=[cp.asnumpy(M[:,max(0,j-okno):j+okno+1].max(1)) for j in u]
    return np.array(u,int),e[u] if len(u) else np.zeros(0),np.array(V,np.float16) if V else np.zeros((0,M.shape[0]),np.float16)
def portret(d,u):
    """dlya kazhdogo sobytiya: chistye otschety i fon po 12 detektoram i 5 kanalam v oknah +-4 s i +-16 s, kvaternion, mesto apparata"""
    R=np.zeros((len(u),2,2,5,12),np.float32); A=np.zeros((len(u),7),np.float64); c=d['cnt']; ex=d['ex'].astype(np.float32)
    for k,j in enumerate(u):
        b=int(j)*8+4; i0,i1=max(0,b-400),min(NT,b+401); q=np.arange(i0,i1); m=(np.abs(q-b)>100); f=c[:,:,i0:i1].astype(np.float32); e=ex[:,i0:i1]; 
        rt=f[:,:,m].sum(2)/np.maximum(e[:,m].sum(1),1.)[:,None]
        for w,h in enumerate((16,63)): g=np.abs(q-b)<=h; bg=rt*e[:,g].sum(1)[:,None]; R[k,w,0]=(f[:,:,g].sum(2)-bg).T; R[k,w,1]=bg.T
        n=min(NU-1,b//UZ); A[k,:4]=d['Q'][n]; A[k,4:]=d['X'][n]
    return R,A
if __name__=='__main__':
    os.makedirs(O,exist_ok=True); os.makedirs(SHM,exist_ok=True); import cupy as cp; cp.fft.config.get_plan_cache().set_size(8); d0=DT.date.fromisoformat(sys.argv[1]); d1=DT.date.fromisoformat(sys.argv[2]); sh,of,NP=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); D=[(d0+DT.timedelta(i)).isoformat() for i in range(of,(d1-d0).days+1,sh)]; D=[x for x in D if not os.path.exists(f'{O}den/{x}.npz')]; np.random.default_rng(1).shuffle(D); os.makedirs(O+'den',exist_ok=True); P=Poisk(O+'klyuchi337.npz.xz'); print('klyuchej',P.n,'sutok',len(D),flush=True); t0=time.time(); by=0; n=0; ne=0
    with get_context('spawn').Pool(NP) as p:
        import collections; oc=collections.deque(); di=iter(D); 
        for _ in range(NP+3):
            x=next(di,None)
            if x: oc.append(p.apply_async(sutki,(x,)))
        while oc:
            r=None
            for q in range(len(oc)):
                if oc[q].ready(): r=oc[q]; del oc[q]; break
            if r is None: time.sleep(.02); continue
            dd,f,inf=r.get(); x=next(di,None)
            if x: oc.append(p.apply_async(sutki,(x,)))
            n+=1
            if f is None: open(O+'osh.log','a').write(f'{dd} {inf}\n'); continue
            d=np.load(f); d={k:d[k] for k in d.files}; os.remove(f); by+=inf; t1=time.time(); M,ocu=P.den(d); u,e,V=sobytiya(cp,M); PR,AT=portret(d,u); hh=cp.asnumpy(cp.histogram(M[:,::3].astype(cp.float32),bins=cp.asarray([-99.,5,6,6.5,7,7.5,8,9,10,12,15,20,1e6]))[0]); np.savez_compressed(f'{O}den/{dd}.npz',u=u,e=e,V=V,PR=PR,AT=AT,t0=d['t0'],hh=hh,vid=cp.asnumpy((~ocu).mean(0)).astype(np.float16)); ne+=len(u); del M; tk=time.time()-t1
            if n%25==0 or n<4: print(time.strftime('%H:%M:%S',time.gmtime()),n,len(D),dd,'sobytij',len(u),'vsego',ne,round(by/1e9,1),'GB',round(time.time()-t0),'s; karta',round(tk,2),'s; ost min',round((time.time()-t0)/n*(len(D)-n)/60),flush=True)
    print('KONEC',n,ne,round(time.time()-t0),flush=True)
