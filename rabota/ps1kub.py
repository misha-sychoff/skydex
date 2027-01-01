# N343 ps1kub.py : otdel'nye ekspozicii Pan-STARRS (warps) -> kub "mesto-vremya" s krupnymi pikselyami
# python3 ps1kub.py <yach.json> <papka> <nachalo> <konec> <processov> [gruppa=4]
import os; os.environ.setdefault('NUMBA_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,re,io,json,time,warnings,numpy as np,requests; warnings.filterwarnings('ignore')
from numba import njit
from astropy.io import fits
B='https://stpubdata.s3.us-east-1.amazonaws.com/'; PR='panstarrs/ps1/public/rings.v3.skycell/'
PLOHO=1|2|4|8|16|32|64|256|8192      # detektor, flat, dark, pusto, CTE, nasyshchenie, nizkoe, kosm. chastica, plohaya svertka
MYAGKO=128|512|1024|2048|16384       # burntool, luchi, prizrak, sled sputnika, srednyaya svertka
S=None
def ses():
    global S
    if S is None: S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=4,max_retries=4)); S.headers['User-Agent']='python-requests (citizen astronomy research)'
    return S
def spisok(c,s):
    t=ses().get(B,params={'list-type':'2','prefix':f'{PR}{c}/{s:03d}/','max-keys':'1000'},timeout=60).text; return [(a,int(n)) for a,n in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',t,flags=re.S)]
@njit(cache=True,nogil=True)
def gruppa(I,M,g,plo,mya):
    ny,nx=I.shape[0]//g,I.shape[1]//g; X=np.empty((ny,nx),np.float32); V=np.empty((ny,nx),np.uint8); F=np.empty((ny,nx),np.uint8); nn=g*g
    for j in range(ny):
        for i in range(nx):
            s=0.; n=0; f=0
            for a in range(j*g,j*g+g):
                for c in range(i*g,i*g+g):
                    m=M[a,c]
                    if m&plo: continue
                    v=I[a,c]
                    if not np.isfinite(v): continue
                    s+=v; n+=1
                    if m&mya: f+=1
            X[j,i]=s/n*nn if n*2>=nn else np.nan; V[j,i]=int(round(15.*n/nn)); F[j,i]=int(round(15.*f/nn))
    return X,V,F
def fon(X,t=48):
    """medianyj fon i shum po kletkam t x t, gladko mezhdu nimi"""
    ny,nx=X.shape; ky,kx=max(1,ny//t),max(1,nx//t); m=np.full((ky,kx),np.nan,np.float32); s=m.copy()
    for j in range(ky):
        for i in range(kx):
            a=X[j*ny//ky:(j+1)*ny//ky,i*nx//kx:(i+1)*nx//kx]; a=a[np.isfinite(a)]
            if len(a)<t*t//6: continue
            q=np.median(a); d=np.median(np.abs(a-q))*1.4826
            for _ in range(2): b=a[np.abs(a-q)<3*d]; q=np.median(b); d=np.median(np.abs(b-q))*1.4826*1.015
            m[j,i]=q; s[j,i]=d
    if not np.isfinite(m).any(): return None,None
    for A in (m,s): A[~np.isfinite(A)]=np.nanmedian(A)
    from scipy.ndimage import map_coordinates
    yy=(np.arange(ny)+.5)*ky/ny-.5; xx=(np.arange(nx)+.5)*kx/nx-.5; G=np.meshgrid(yy,xx,indexing='ij')
    return map_coordinates(m,G,order=1,mode='nearest').astype(np.float32),map_coordinates(s,G,order=1,mode='nearest').astype(np.float32)
def kadr(a):
    u,g=a; t0=time.time()
    for k in range(4):
        try:
            r=ses().get(B+u,timeout=120); r.raise_for_status(); m=ses().get(B+u.replace('.fits','.mask.fits'),timeout=120); m.raise_for_status(); break
        except Exception as e:
            if k==3: return u,None,str(e)[:80]
            time.sleep(1+2*k)
    t1=time.time()
    try:
        h=fits.open(io.BytesIO(r.content)); I=h[1].data.astype(np.float32); H=h[1].header; M=fits.open(io.BytesIO(m.content))[1].data.astype(np.uint16)
        if M.shape!=I.shape: return u,None,'razmer maski'
        X,V,F=gruppa(I,M,g,PLOHO,MYAGKO); ok=np.isfinite(X).mean()
        if ok<.03: return u,None,'pusto'
        mm,ss=fon(X)
        if mm is None: return u,None,'net fona'
        k=10**(-.4*(H['HIERARCH FPA.ZP']-23.9))/H['EXPTIME']; X-=mm     # mikroyanskie na krupnyj piksel'
        met=dict(f=re.search(r'\.wrp\.([grizy])\.',u).group(1),mjd=float(H['MJD-OBS']),exp=float(H['EXPTIME']),zp=float(H['HIERARCH FPA.ZP']),see=float(H['HIERARCH CHIP.SEEING'])*.25,k=float(k),gain=float(H['HIERARCH CELL.GAIN']),ok=float(ok),fon=float(np.median(mm)),sh=float(np.median(ss)*k),crval=(H['CRVAL1'],H['CRVAL2']),crpix=(H['CRPIX1'],H['CRPIX2']),n=I.shape,reg=str(H.get('HIERARCH FPA.COMMENT',''))[:40],t=(round(t1-t0,2),round(time.time()-t1,2)),mb=(len(r.content)+len(m.content))/1e6)
        return u,(np.clip(X/ss,-3e4,3e4).astype(np.float16) if False else X*k,(ss*k).astype(np.float32),V,F),met
    except Exception as e: return u,None,repr(e)[:90]
# hranenie: znachenie/shum v shkale asinh s shagom ~0,1 shuma, int16; potom szhatie blosc
def szhat(x): return np.round(np.arcsinh(x/2.)*20.).astype(np.int16)
def razv(q): return np.sinh(q.astype(np.float32)/20.)*2.
def yacheika(y,pap,pool,g):
    import blosc2
    nm=f"{pap}/{y['c']}_{y['s']:03d}.npz"
    if os.path.exists(nm): return None
    f=[a for a,_ in spisok(y['c'],y['s']) if re.search(r'\.wrp\.[grizy]\.\d+_\d+\.fits$',a)]; Q=[];E=[];VV=[];MT=[];osh=[]
    for u,a,met in pool.imap_unordered(kadr,[(x,g) for x in f]):
        if a is None: osh.append((u.split('/')[-1],met)); continue
        X,s,V,F=a; z=X/s; bad=~np.isfinite(z); z[bad]=0; q=szhat(z); q[bad]=-32768; sh=s[::48,::48]; Q.append(blosc2.compress2(q,cparams=dict(codec=blosc2.Codec.ZSTD,clevel=3,typesize=2,filters=[blosc2.Filter.BITSHUFFLE],nthreads=1))); VV.append(blosc2.compress2((V|(F<<4)).astype(np.uint8),cparams=dict(codec=blosc2.Codec.ZSTD,clevel=3,typesize=1,nthreads=1))); E.append(s.astype(np.float16)[::16,::16]); met['im']=u.split('/')[-1]; MT.append(met); sha=q.shape
    if not Q: return osh
    o=np.argsort([m['mjd'] for m in MT]); MT=[MT[i] for i in o]
    with open(nm+'.chast','wb') as w: np.savez(w,Q=np.array([np.frombuffer(Q[i],np.uint8) for i in o],object),V=np.array([np.frombuffer(VV[i],np.uint8) for i in o],object),E=np.stack([E[i] for i in o]),meta=json.dumps(dict(y=y,sha=sha,g=g,kad=MT,osh=osh)))
    os.replace(nm+'.chast',nm); return MT
def chit(nm,kad=None):
    """vernut' kub: z (znachenie/shum), shum (mkYan), dolya horoshih, flagi, meta"""
    import blosc2
    d=np.load(nm,allow_pickle=True); m=json.loads(str(d['meta'])); sha=tuple(m['sha']); k=range(len(m['kad'])) if kad is None else kad
    Z=np.stack([np.frombuffer(blosc2.decompress2(d['Q'][i].tobytes()),np.int16).reshape(sha) for i in k]); V=np.stack([np.frombuffer(blosc2.decompress2(d['V'][i].tobytes()),np.uint8).reshape(sha) for i in k]); return Z,V,d['E'][list(k)].astype(np.float32),m
if __name__=='__main__':
    import multiprocessing as mp
    Y=json.load(open(sys.argv[1]))[int(sys.argv[3]):int(sys.argv[4])]; pap=sys.argv[2]; np_=int(sys.argv[5]); g=int(sys.argv[6]) if len(sys.argv)>6 else 4; os.makedirs(pap,exist_ok=True); t0=time.time(); gb=0; n=0
    gruppa(np.zeros((8,8),np.float32),np.zeros((8,8),np.uint16),g if g<=8 else 8,1,2)
    with mp.get_context('fork').Pool(np_,maxtasksperchild=200) as pool:
        for i,y in enumerate(Y):
            try: m=yacheika(y,pap,pool,g)
            except Exception as e: print('OSHIBKA',y['c'],y['s'],repr(e)[:120],flush=True); continue
            if m: gb+=sum(k['mb'] for k in m if 'mb' in k)/1e3; n+=1
            print(time.strftime('%H:%M:%S',time.gmtime()),i+1,len(Y),y['c'],y['s'],'kadrov',len(m) if m else 0,round(gb,1),'GB',round(time.time()-t0),'s, ostalos min',round((time.time()-t0)/(i+1)*(len(Y)-i-1)/60),flush=True)
