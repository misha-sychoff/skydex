# N313 stupen' 1: vse prohody ShadowCam nad vechnoj ten'yu -> kletki 1024 m, 2 m na tochku.  stopka.py <spisok.parquet> <vyhod> <processov>
import os,sys,time,json,struct,warnings,numpy as np,cv2,pandas as pd
os.environ.update(GDAL_HTTP_TIMEOUT='90',GDAL_HTTP_CONNECTTIMEOUT='20',GDAL_HTTP_MAX_RETRY='4',GDAL_HTTP_RETRY_DELAY='2',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_NUM_THREADS='1',GDAL_HTTP_USERAGENT='python-requests (citizen astronomy research)',GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES',CPL_VSIL_CURL_CACHE_SIZE='16000000',GDAL_CACHEMAX='64')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import rasterio,zstandard,ogni,zima,privyazka
warnings.filterwarnings('ignore'); cv2.setNumThreads(1)
SB='https://pds.shadowcam.im-ldi.com'; KL=1024.; PX=2.; NP=int(KL/PX)
def adr(n,t,suf): return '%s/observation/%d/%03d/%s/%s%s'%(SB,t.year,t.dayofyear,n,n[:-1],suf)
XT=lambda q:[int(q['xterm%d'%k]) for k in range(5)]; BT=lambda q:[int(q['bterm%d'%k]) for k in range(1,6)]
SC=ogni.SC.astype(int)
def obz16(u,m):
    """umen'shennyj v 16 raz kadr -> (strok/16, 192) v linejnyh edinicah, nan gde nasyshchenie"""
    with rasterio.open('/vsicurl/'+u,OVERVIEW_LEVEL=3) as S: z=S.read(1)
    W=z.shape[1]; pl=np.zeros(W,bool)
    for k in range(7):
        a,b=max(0,k*524-2),k*524+10; pl[a//16:min(W,(b-1)//16+1)]=True
    d=m[z].astype(np.float32); d[z>=246]=np.nan; good=np.flatnonzero(~pl); c=np.array([SC[16*b:16*b+16].mean() for b in range(192)]); u_=(c+.5)/16-.5; j=np.searchsorted(good,u_); j=np.clip(j,1,len(good)-1); a,b=good[j-1],good[j]; w=np.clip((u_-a)/(b-a),0,1).astype(np.float32); return d[:,a]*(1-w)+d[:,b]*w
def kletki(P,N,M):
    """kletki vechnoj teni pod kadrom i obratnoe preobrazovanie v uzlah 9x9: -> spisok (i,j), R (n,9,9), C (n,9,9)"""
    r=np.unique(np.append(np.arange(0,N,96),N-1)).astype(float); c=np.linspace(0,3071,33); G=P(*np.meshgrid(r,c,indexing='ij')); ti=np.floor(G[...,0]/KL).astype(int); tj=np.floor(G[...,1]/KL).astype(int); S={(a,b) for a,b in zip(ti.ravel(),tj.ravel())}; S=[s for s in S if s in M]
    if not S: return [],None,None
    from scipy.spatial import cKDTree
    T=cKDTree(G.reshape(-1,2)); g=np.arange(9)*KL/8; X=np.array([[(a*KL+g)[None,:].repeat(9,0),(b*KL+g)[:,None].repeat(9,1)] for a,b in S]).transpose(0,2,3,1) # (n,9 y,9 x,2)
    d,k=T.query(X.reshape(-1,2)); rr=r[k//33].astype(float); cc=c[k%33].astype(float); xy=X.reshape(-1,2)
    for it in range(5):
        p=P(rr,cc); dr=(P(rr+8,cc)-P(rr-8,cc))/16; dc=(P(rr,cc+8)-P(rr,cc-8))/16; e=xy-p; D=dr[:,0]*dc[:,1]-dr[:,1]*dc[:,0]; a=(e[:,0]*dc[:,1]-e[:,1]*dc[:,0])/D; b=(dr[:,0]*e[:,1]-dr[:,1]*e[:,0])/D; rr=rr+np.clip(a,-3000,3000); cc=cc+np.clip(b,-3000,3000)
    sr=float(np.median(np.hypot(dr[:,0],dr[:,1]))); sc=float(np.median(np.hypot(dc[:,0],dc[:,1]))); R=rr.reshape(-1,9,9); C=cc.reshape(-1,9,9); return S,R,C,sr,sc
_g=(np.arange(NP)+.5)/NP*8; GX,GY=[z.astype(np.float32) for z in np.meshgrid(_g,_g)]
def odin(v):
    n=v['image_name']; f=os.path.join(VY,n+'.kl')
    if os.path.exists(f): return n,'est',0,()
    t0=time.time(); t=pd.Timestamp(v['start_time'])
    try:
        xt=XT(v); m,w=ogni.tabl(xt,zima.bt_(xt,BT(v))); u=adr(n,t,'SE_cog.tif'); MR=obz16(u,m); N=int(v['lines']); jug=v['center_latitude']<0; MR=MR[:N//16]; t1=time.time()
        P,sv=privyazka.privyazat(MR,16,privyazka.geo2(v),adr(n,t,'S_map_raw.tif'),jug,N-1)
        if P is None: P,sv=privyazka.privyazat(MR,16,zima.geo(v),adr(n,t,'S_map_raw.tif'),jug,N-1)
        if P is None: open(f,'wb').write(struct.pack('<I',2)+b'[]'); return n,'bez privyazki',0,()
        t2=time.time(); q=kletki(P,N,MASK[jug]); 
        if not q[0]: open(f,'wb').write(struct.pack('<I',2)+b'[]'); return n,'pusto',0,()
        S,R,C,sr,sc=q; O=[]; H=[]; z_=zstandard.ZstdCompressor(level=3); L=[]
        for k,s in enumerate(S):
            ins=(R[k]>=0)&(R[k]<=N-1)&(C[k]>=0)&(C[k]<=3071)
            if ins.mean()<.2: continue
            L.append((max(0,int(R[k][ins].min())-160),min(N,int(R[k][ins].max())+161),k))
        L.sort(); GR=[]
        for a,b,k in L:
            a=a//256*256; b=min(N,-(-b//256)*256)
            if GR and a<=GR[-1][1]: GR[-1][1]=max(b,GR[-1][1]); GR[-1][2].append(k)
            else: GR.append([a,b,[k]])
        with rasterio.open('/vsicurl/'+u) as src:
            # nol' kanalov po odnoj polose
            mid=GR[len(GR)//2][0]; z=src.read(1,window=((mid,min(N,mid+256)),(0,3144))); nl=np.array([np.median(m[z[:,k*524+2:k*524+10]].mean(1)) for k in range(6)])+.6; nz=np.repeat(nl,32); byt=0
            for a,b,ks in GR:
                # est' li svet? po umen'shennomu kadru
                D16=MR[a//16:-(-b//16)]-nz
                if not np.nanpercentile(D16,75)>5: continue
                # delim dlinnye kuski
                for a1 in range(a,b,8192):
                    b1=min(b,a1+8192); kk=[k for k in ks if R[k].max()+160>=a1 and R[k].min()-160<b1]
                    if not kk: continue
                    lo=max(a,a1-768); hi=min(b,b1+768); z=src.read(1,window=((lo,hi),(0,3144))); byt+=z.size; nn=np.array([np.median(m[z[:,k*524+2:k*524+10]].mean(1)) for k in range(6)])+.6; zz=z[:,SC]; D=m[zz]-np.repeat(nn,512).astype(np.float32); ok=(zz<250).astype(np.float32); D[zz>=250]=0
                    sg=[.5*np.sqrt(max(0.,(PX/x)**2-1)) for x in (sr,sc)]
                    if max(sg)>.25: D=cv2.GaussianBlur(D,(0,0),sigmaX=max(sg[1],.05),sigmaY=max(sg[0],.05)); ok2=cv2.erode(ok,np.ones((3,3),np.uint8))
                    else: ok2=ok
                    for k in kk:
                        rc=R[k].mean(); 
                        if not(a1<=np.clip(rc,a,b-1)<b1): continue
                        mr=cv2.remap(R[k].astype(np.float32),GX,GY,cv2.INTER_LINEAR)-lo; mc=cv2.remap(C[k].astype(np.float32),GX,GY,cv2.INTER_LINEAR); T=cv2.remap(D,mc,mr,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0); V=cv2.remap(ok2,mc,mr,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>.99; V&=(mr>=1)&(mr<hi-lo-1)&(mc>=2)&(mc<3069); M=MASK[jug][S[k]]; Q=V&M
                        if Q.sum()<.15*NP*NP: continue
                        md=float(np.median(T[Q]))
                        if md<5: continue
                        p9=float(np.percentile(T[Q],99.7)); q8=np.zeros((NP,NP),np.uint8); q8[V]=np.clip(np.round(250*np.sqrt(np.clip(T[V]+4,0,None)/(p9+4))),1,255); c=z_.compress(q8.tobytes()); H.append(dict(i=int(S[k][0]),j=int(S[k][1]),p9=round(p9,2),md=round(md,2),d=round(float(Q.mean()),3),r=round(float(rc)),c=round(float(C[k][4,4])),l=len(c))); O.append(c)
        h=json.dumps(H).encode(); open(f+'.p','wb').write(struct.pack('<I',len(h))+h+b''.join(O)); os.replace(f+'.p',f); return n,'',len(O),(round(t1-t0,1),round(t2-t1,1),round(time.time()-t2,1),round(byt/1e6),round(sr,2),round(sc,2))
    except Exception as e:
        return n,'osh '+repr(e)[:160],0,()
def chitat(f,k=None):
    """-> zagolovok, funkciya chteniya kletki"""
    b=open(f,'rb').read() if k is None else None; n=struct.unpack('<I',b[:4])[0]; H=json.loads(b[4:4+n]); p=4+n; d=zstandard.ZstdDecompressor(); T=[]
    for h in H: T.append(np.frombuffer(d.decompress(b[p:p+h['l']],max_output_size=NP*NP),np.uint8).reshape(NP,NP)); p+=h['l']
    return H,T
def maski(fs):
    """kletki s vechnoj ten'yu: {jug: {(i,j): maska 512x512}} iz masok LOLA 120 m (minus 240 m)"""
    Z=np.load(fs); O={}
    for jug,nm in ((True,'S'),(False,'N')):
        M=(Z[nm]>0).astype(np.uint8); i,j=np.nonzero(M); x=(j-3811.5)*120.; y=(3811.5-i)*120.; from collections import Counter
        c=Counter(zip(np.floor(x/KL).astype(int).tolist(),np.floor(y/KL).astype(int).tolist())); D={}
        for (a,b),n in c.items():
            if n*14400./KL**2<.2: continue
            D[(a,b)]=(a,b)
        O[jug]=Lm(D,M)
    return O
class Lm(dict):
    """lenivye maski kletok"""
    def __init__(s,D,M): super().__init__(D); s.M=M; s.k={}
    def __getitem__(s,t):
        if t not in s.k:
            if len(s.k)>400: s.k.clear()
            a,b=t; g=(np.arange(NP)+.5)*PX; X,Y=np.meshgrid(a*KL+g,b*KL+g); s.k[t]=cv2.remap(s.M,((X/120.)+3811.5).astype(np.float32),(3811.5-Y/120.).astype(np.float32),cv2.INTER_NEAREST)>0
        return s.k[t]
if __name__=='__main__':
    import multiprocessing as mp
    sp=pd.read_parquet(sys.argv[1]); VY=sys.argv[2]; os.makedirs(VY,exist_ok=True); MASK=maski(os.path.join(os.path.dirname(os.path.abspath(__file__)),'psr120.npz')); est={x[:-3] for x in os.listdir(VY) if x.endswith('.kl')}; sp=sp[~sp.image_name.isin(est)]; L=[r._asdict() for r in sp.itertuples(index=False)]; print('kadrov',len(L),'kletok',len(MASK[True]),len(MASK[False]),flush=True); t0=time.time(); nk=no=0
    with mp.get_context('fork').Pool(int(sys.argv[3])) as po:
        for j,(n,e,k,s) in enumerate(po.imap_unordered(odin,L),1):
            nk+=k; no+=e.startswith('osh')
            if e.startswith('osh') or j%20==0: print(time.strftime('%H:%M:%S'),j,'iz',len(L),n,e,k,s,'kletok',nk,'osh',no,'ostalos min',round((time.time()-t0)/j*(len(L)-j)/60),flush=True)
    print('KONEC',flush=True)
