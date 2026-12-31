
# N309 chast' 2: vechnaya ten'. cep2.py <spisok.parquet> <vyhod> <processov> <soedinenij> [k/n]
import os,sys,time,json,zlib,hashlib,numpy as np,cv2,requests,pandas as pd,multiprocessing as mp,traceback
os.environ.update(GDAL_HTTP_TIMEOUT='90',GDAL_HTTP_CONNECTTIMEOUT='20',GDAL_HTTP_MAX_RETRY='4',GDAL_HTTP_RETRY_DELAY='2',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_NUM_THREADS='1')
sys.path.insert(0,'/content/luna'); import ogni,zima,privyazka
from numpy.lib.stride_tricks import sliding_window_view
cv2.setNumThreads(1); UA={'User-Agent':'python-requests (citizen astronomy research)'}; SB='https://pds.shadowcam.im-ldi.com'
K3=zima.K3; KN=zima.KN
def adr(n,st,suf): return '%s/observation/%d/%03d/%s/%s%s'%(SB,st.year,st.dayofyear,n,n[:-1],suf)
XT=lambda q:[int(q['xterm%d'%k]) for k in range(5)]; BT=lambda q:[int(q['bterm%d'%k]) for k in range(1,6)]
KR=np.zeros(3072,bool)
for _k in range(0,3073,512): KR[max(0,_k-4):_k+4]=True
def poisk(a,m,por,fonmax,znak,podsad=None,B=4096):
    """tochki yarche (znak=1) ili temnee (znak=-1) fona; -> massiv, shtampy 7x7, tyomnaya maska 64x64"""
    td=zima.temn(a,m); T=len(a); O=[]; SH=[]; TM=np.zeros((T//64+1,48),np.float32)
    for y in range(0,T,B):
        y0=max(0,y-24); y1=min(T,y+B+24); u=a[y0:y1][:,ogni.SC]
        if (u==255).mean()>.985: continue
        D=(m[u]-td).astype(np.float32)
        if podsad is not None:
            for (r,c,f,sr,sc) in podsad:
                if y0+4<=r<y1-4:
                    gy=np.exp(-.5*((np.arange(-3,4)-sr)/zima.SG)**2); gx=np.exp(-.5*((np.arange(-3,4)-sc)/zima.SG)**2); p=np.outer(gy,gx); p/=p.sum(); D[int(r)-y0-3:int(r)-y0+4,int(c)-3:int(c)+4]+=f*p
        b11=cv2.boxFilter(D,-1,(13,13),normalize=False); b5=cv2.boxFilter(D,-1,(5,5),normalize=False); bg=(b11-b5)/144.; C=D-bg; D2=np.minimum(np.abs(C),12.)**2
        v=(cv2.boxFilter(D2,-1,(13,13),normalize=False)-cv2.boxFilter(D2,-1,(5,5),normalize=False))/144.; s=np.sqrt(np.maximum(v,1.6**2)); fo=cv2.blur(np.minimum(D,200.),(41,41)); Z=cv2.filter2D(C,-1,K3)/(s*KN)
        ok=(fo<fonmax)&(cv2.dilate((u==255).astype(np.uint8),np.ones((61,61),np.uint8))==0); ok[:,KR]=False
        q=ok[y-y0:y-y0+min(B,T-y)].astype(np.float32); h=len(q)//64*64
        if h: TM[y//64:y//64+h//64]=q[:h].reshape(h//64,64,48,64).mean((1,3))
        for zn in znak:
            W=Z*zn; P=ok&(W>por)&(W>=cv2.dilate(W,np.ones((5,5),np.uint8)))
            for r,c in np.argwhere(P):
                if not(y<=r+y0<y+B) or r<4 or r>=len(D)-4 or c<4 or c>=3068: continue
                q=C[r-3:r+4,c-3:c+4]; O.append((zn,r+y0,c,Z[r,c],q[2:5,2:5].sum(),q[3,3],bg[r,c],fo[r,c],s[r,c])); SH.append(q.astype(np.float16))
    return np.array(O,np.float32).reshape(-1,9),np.array(SH,np.float16).reshape(-1,7,7),TM,td
def odin(z):
    i,v=z; n=v['image_name']; f=os.path.join(VY,n+'.npz')
    if os.path.exists(f): return n,'est',0,0,0
    t0=time.time(); t=pd.Timestamp(v['start_time']); tf='/dev/shm/%s.tif'%n
    try:
        with SEM:
            for po in range(4):
                try:
                    r=requests.get(adr(n,t,'SE_cog.tif'),headers=UA,timeout=120)
                    if r.status_code==200: break
                except Exception: r=None
                time.sleep(3+5*po)
            if r is None or r.status_code!=200: return n,'net fajla',0,0,0
            open(tf,'wb').write(r.content); del r
        t1=time.time(); a=ogni.syroj(tf); os.unlink(tf); xt=XT(v); bt=zima.bt_(xt,BT(v)); m,w=ogni.tabl(xt,bt); N=len(a)-1; jug=v['center_latitude']<0; f0=privyazka.geo2(v)
        m2=m.copy(); m2[255]=np.nan; k=16; nn=len(a)//k; MR=np.empty((nn,3072//k),np.float32)
        for j in range(0,nn,256): u=m2[a[j*k:min(nn,j+256)*k][:,ogni.SC]]; MR[j:j+256]=u.reshape(len(u)//k,k,3072//k,k).mean((1,3))
        P=None; er=''
        try:
            P,sv=privyazka.privyazat(MR,k,f0,adr(n,t,'S_map_raw.tif'),jug,N)
            if P is None: f0=zima.geo(v); P,sv=privyazka.privyazat(MR,k,f0,adr(n,t,'S_map_raw.tif'),jug,N)
        except Exception as e: er=repr(e)[:120]
        g=P if P is not None else f0; ost=float(np.median(np.hypot(sv[:,2],sv[:,3]))) if P is not None else -1.; t2=time.time()
        h=int(hashlib.md5(n.encode()).hexdigest()[:8],16); rn=np.random.default_rng(h); pod=None
        if h%20==0: pod=[(rn.uniform(10,N-10),rn.uniform(10,3060),10**rn.uniform(1.0,3.2),rn.uniform(-.5,.5),rn.uniform(-.5,.5)) for _ in range(300)]; pod=[(int(p[0]),int(p[1]),p[2],p[3],p[4]) for p in pod]
        O,SH,TM,td=poisk(a,m,POR,FON,(1,-1),pod)
        xy=g(O[:,1].astype(float),O[:,2].astype(float)) if len(O) else np.zeros((0,2)); gr=np.append(np.arange(0,N,1024),N); gc=np.linspace(0,3071,7); G=g(*np.meshgrid(gr.astype(float),gc,indexing='ij'))
        np.savez_compressed(f+'.tmp.npz',O=O,SH=SH,TM=np.round(TM*255).astype(np.uint8),xy=xy.astype(np.float64),G=G.astype(np.float32),gr=gr,td=td[::512].astype(np.float32),priv=np.array([P is not None,ost]),pod=np.array(pod if pod else []),N=N,h=v['spacecraft_altitude'],tl=v['line_rate_ms']); os.replace(f+'.tmp.npz',f)
        return n,er or ('' if P is not None else 'bez privyazki'),len(O),float(TM.mean()),(round(t1-t0,1),round(t2-t1,1),round(time.time()-t2,1),round(ost,1))
    except Exception as e:
        if os.path.exists(tf): os.unlink(tf)
        return n,'osh '+repr(e)[:200],0,0,0
def nach(s,vy,por,fon):
    global SEM,VY,POR,FON; SEM=s; VY=vy; POR=por; FON=fon
if __name__=='__main__':
    sp=pd.read_parquet(sys.argv[1]); VY=sys.argv[2]; NP=int(sys.argv[3]); NS=int(sys.argv[4]); os.makedirs(VY,exist_ok=True)
    if len(sys.argv)>5: k,n=map(int,sys.argv[5].split('/')); sp=sp.iloc[k::n]
    est={x[:-4] for x in os.listdir(VY) if x.endswith('.npz') and not x.endswith('.tmp.npz')}; sp=sp[~sp.image_name.isin(est)]; print('kadrov',len(sp),flush=True)
    ctx=mp.get_context('fork'); s=ctx.Semaphore(NS); L=[(i,r._asdict()) for i,r in enumerate(sp.itertuples(index=False))]; t0=time.time(); no=nt=0; S=0.
    with ctx.Pool(NP,nach,(s,VY,5.,6.),maxtasksperchild=40) as p:
        for j,(n,e,nto,tm,sek) in enumerate(p.imap_unordered(odin,L),1):
            no+=e not in ('','est'); nt+=nto; S+=tm
            if (e and e!='est') or j%10==0: print(time.strftime('%H:%M:%S'),j,'iz',len(L),n,e,nto,round(tm,2),sek,'vsego tochek',nt,'osh',no,'sr. tyomnaya dolya',round(S/j,2),'ostalos min',round((time.time()-t0)/j*(len(L)-j)/60),flush=True)
    print('KONEC',flush=True)
