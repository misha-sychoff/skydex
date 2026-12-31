# N316 para316.py <pary.parquet> <papka> <processov> <ochered'> [plitok na paru, 0 = vse] : chitaet pary HiRISE (COG, AWS), grubo sovmeshchaet, skladyvaet plitki 512x512
import os,sys,time,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
os.environ.update(AWS_NO_SIGN_REQUEST='YES',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES',AWS_REGION='us-west-2',GDAL_INGESTED_BYTES_AT_OPEN='65536',CPL_VSIL_CURL_CHUNK_SIZE='2097152',CPL_VSIL_CURL_CACHE_SIZE='33554432',GDAL_CACHEMAX='192',GDAL_HTTP_MAX_RETRY='5',GDAL_HTTP_RETRY_DELAY='1',GDAL_HTTP_TIMEOUT='90',GDAL_NUM_THREADS='2')
import cv2; cv2.setNumThreads(1)
RM=3396190.; pu=lambda i: f'/vsis3/astrogeo-ard/mars/mro/hirise/uncontrolled/{i}/{i}.tif'; T=512; SH=448
def krat(g): return int(2**max(0,min(6,round(np.log2(1./g)))))
def okno(h,X0,Y0,dx,dy,W,H):
    """snimok h -> uint16 na obshchej setke (metry na mestnosti), 0 = net dannyh"""
    import rasterio; from rasterio.windows import Window
    g=h['gsd']; k=krat(g)
    with rasterio.open(pu(h['id'])) as s: ov=s.overviews(1); kk=k if k in ov else 1; lv=ov.index(kk) if kk>1 else None
    with (rasterio.open(pu(h['id']),overview_level=lv) if lv is not None else rasterio.open(pu(h['id']))) as s:
        t=s.transform; st=t.a; x0,y0=t.c,t.f; c0=int(max(0,np.floor((X0-x0)/st)-2)); c1=int(min(s.width,np.ceil((X0+W*dx-x0)/st)+2)); r0=int(max(0,np.floor((y0-Y0)/st)-2)); r1=int(min(s.height,np.ceil((y0-Y0+H*dy)/st)+2))
        if c1-c0<32 or r1-r0<32: return None
        a=s.read(1,window=Window(c0,r0,c1-c0,r1-r0))
    f=dx/st
    if f>1.25: b=cv2.blur(a,(int(round(f))|1 if round(f)>1 else 3,1)); a=np.where(a>0,b,0).astype(a.dtype)
    M=np.array([[dx/st,0,(X0+.5*dx-x0)/st-.5-c0],[0,dy/st,(y0-Y0+.5*dy)/st-.5-r0]],np.float64); return cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
def filtr(a,n=8):
    v=(a>0).astype(np.float32); h,w=a.shape[0]//n,a.shape[1]//n; b=cv2.resize(a[:h*n,:w*n].astype(np.float32),(w,h),interpolation=cv2.INTER_AREA); v=cv2.resize(v[:h*n,:w*n],(w,h),interpolation=cv2.INTER_AREA); m=v>.98; b=np.where(m,b,0); f=lambda x,s: cv2.GaussianBlur(x,(0,0),s); mf=m.astype(np.float32); lo=f(b,8.)/np.maximum(f(mf,8.),1e-3); d=(f(b,1.)/np.maximum(f(mf,1.),1e-3)-lo)*mf; s=np.sqrt(f(d*d,12.)/np.maximum(f(mf,12.),1e-3))+1e-3; return np.clip(d/s,-3,3)*cv2.erode(m.astype(np.uint8),np.ones((5,5),np.uint8))
def grubo(a,b,md=75,n=8):
    """sdvig (dy,dx) v polnyh tochkah: b(p+d)=a(p)"""
    A,B=filtr(a,n),filtr(b,n); h,w=cv2.getOptimalDFTSize(A.shape[0]+md),cv2.getOptimalDFTSize(A.shape[1]+md); X=np.fft.irfft2(np.conj(np.fft.rfft2(A,(h,w)))*np.fft.rfft2(B,(h,w)),(h,w)); iy=np.r_[0:md+1,h-md:h]; ix=np.r_[0:md+1,w-md:w]; X=X[iy][:,ix]; sm=cv2.GaussianBlur(X.astype(np.float32),(0,0),.7); k=int(sm.argmax()); y,x=divmod(k,X.shape[1]); z=(sm.flat[k]-np.median(sm))/(1.48*np.median(np.abs(sm-np.median(sm)))+1e-9); return int((y if y<=md else y-2*md-1)*n),int((x if x<=md else x-2*md-1)*n),float(z)
def para(p):
    t0=time.time(); im=f"{p['id_a'][:-4]}__{p['id_b'][:-4]}"; O=[]
    try:
        while len([f for f in os.listdir(OUT) if f.endswith('.gotov.npz')])>=OCH: time.sleep(2)
        x0,y0,x1,y1=[RM*np.radians(p[k]) for k in ('lo0','la0','lo1','la1')]; fi=np.radians((p['la0']+p['la1'])/2); dy=float(np.clip(max(p['gsd_a']*krat(p['gsd_a']),p['gsd_b']*krat(p['gsd_b'])),.85,1.35)); dx=dy/np.cos(fi); W=int((x1-x0)/dx)+1; Hv=int((y1-y0)/dy)+1; nk=max(1,int(np.ceil(Hv/8192))); hk=int(np.ceil(Hv/nk)); rn=np.random.default_rng(abs(hash(im))%2**32)
        if W>16000 or nk>8: return im,'velika',0,0
        for q in range(nk):
            H=min(hk+64,Hv-q*hk); Y0=y1-q*hk*dy
            if H<600: continue
            a=okno(dict(id=p['id_a'],gsd=p['gsd_a']),x0,Y0,dx,dy,W,H)
            if a is None: continue
            b=okno(dict(id=p['id_b'],gsd=p['gsd_b']),x0,Y0,dx,dy,W,H)
            if b is None: continue
            sy,sx,z=grubo(a,b)
            if z<9: O.append((q,'nesovm',round(z,1))); continue
            L=[]; va=a>0; vb=b>0; S=lambda v: cv2.integral(v.astype(np.uint8))
            Ia,Ib=S(va),S(vb); f=lambda I,y,x:(int(I[y+T,x+T])-int(I[y,x+T])-int(I[y+T,x])+int(I[y,x]))/T/T
            for y in range(0,H-T+1,SH):
                for x in range(0,W-T+1,SH):
                    yb,xb=y+sy,x+sx
                    if yb<0 or xb<0 or yb+T>H or xb+T>W: continue
                    if f(Ia,y,x)>.5 and f(Ib,yb,xb)>.5: L.append((y,x))
            if NPL and len(L)>NPL: L=[L[i] for i in sorted(rn.choice(len(L),NPL,replace=False))]
            for c in range(0,len(L),160):
                M=L[c:c+160]; fo=f'{OUT}/{im}__{q}_{c}'; np.savez(fo+'.wrk',A=np.stack([a[y:y+T,x:x+T] for y,x in M]),B=np.stack([b[y+sy:y+sy+T,x+sx:x+sx+T] for y,x in M]),yx=np.array(M),geo=np.array([x0,Y0,dx,dy,sy,sx,z])); os.replace(fo+'.wrk.npz',fo+'.gotov.npz')
            O.append((q,len(L),round(z,1)))
        return im,'ok',O,round(time.time()-t0,1)
    except Exception as e: return im,repr(e)[:160],O,round(time.time()-t0,1)
def nach(o,k,n):
    global OUT,OCH,NPL; OUT,OCH,NPL=o,k,n
if __name__=='__main__':
    from multiprocessing import get_context
    P=pd.read_parquet(sys.argv[1]); o=sys.argv[2]; os.makedirs(o,exist_ok=True); lg=o.rstrip('/')+'_gotovo.jsonl'; got=set()
    if os.path.exists(lg):
        for l in open(lg): got.add(json.loads(l)[0])
    D=[d for d in P.to_dict('records') if f"{d['id_a'][:-4]}__{d['id_b'][:-4]}" not in got]; print('par',len(D),flush=True); t0=time.time(); F=open(lg,'a')
    with get_context('spawn').Pool(int(sys.argv[3]),initializer=nach,initargs=(o,int(sys.argv[4]),int(sys.argv[5]) if len(sys.argv)>5 else 0),maxtasksperchild=20) as pool:
        for i,r in enumerate(pool.imap_unordered(para,D,chunksize=1)):
            F.write(json.dumps(r)+'\n'); F.flush()
            if i%10==0: print(time.strftime('%H:%M:%S'),i+1,'iz',len(D),r[0],r[1],str(r[2])[:80],r[3],'ostalos min',round((time.time()-t0)/60*(len(D)-i-1)/(i+1)),flush=True)
    open(o.rstrip('/')+'_KONEC','w').write('1'); print('KONEC',flush=True)
