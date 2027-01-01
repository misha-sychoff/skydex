# N325 tritij.py <L_seansy.json> <vyhod> <potokov> : kusok 1503-1517 MGc iz zapisej 0002 Breakthrough Listen bez skachivaniya fajla celikom
# derevo kuskov HDF5 v1 chitaetsya samo: shapka -> uzly -> list'ya -> nuzhnye kuski, vsego 4 zaprosa na fajl
import sys,os,json,time,struct,re,io,numpy as np,requests,h5py,hdf5plugin,threading
from concurrent.futures import ThreadPoolExecutor
UA={'User-Agent':'python-requests (citizen astronomy research)'}; TL=threading.local(); F0=1516.7015
def ses():
    if not hasattr(TL,'s'): TL.s=requests.Session()
    return TL.s
def rng(u,L,po=5):
    """spisok (nachalo,dlina) -> {nachalo: bajty}, odnim zaprosom"""
    for k in range(po):
        try:
            r=ses().get(u,headers=dict(UA,Range='bytes='+','.join(f'{a}-{a+n-1}' for a,n in L)),timeout=(20,120))
            if r.status_code==206:
                c=r.content
                if len(L)==1: return {L[0][0]:c}
                b=b'--'+re.search(r'boundary=(\S+)',r.headers['Content-Type']).group(1).strip('"').encode(); O={}; p=c.find(b)
                while True:
                    h0=p+len(b)
                    if c[h0:h0+2]==b'--' or p<0: break
                    h1=c.find(b'\r\n\r\n',h0)+4; m=re.search(rb'bytes (\d+)-(\d+)/',c[h0:h1]); a,e=int(m.group(1)),int(m.group(2)); O[a]=c[h1:h1+e-a+1]; p=c.find(b,h1+e-a+1)
                if all(a in O or any(x<=a and a+n<=x+len(y) for x,y in O.items()) for a,n in L): return {a:(O[a][:n] if a in O else next(y[a-x:a-x+n] for x,y in O.items() if x<=a and a+n<=x+len(y))) for a,n in L}
            if r.status_code in (403,404): return None
        except requests.RequestException: pass
        time.sleep(2*(k+1)+np.random.rand())
    return None
def uzel(b,nd):
    """uzel dereva kuskov: uroven', [(razmer, maska, koord, adres)]"""
    assert b[:4]==b'TREE' and b[4]==1,b[:6]; lv=b[5]; n=struct.unpack('<H',b[6:8])[0]; p=24; O=[]
    for _ in range(n):
        sz,fm=struct.unpack('<II',b[p:p+8]); co=struct.unpack('<%dQ'%(nd+1),b[p+8:p+8+8*(nd+1)]); p+=8+8*(nd+1); ad=struct.unpack('<Q',b[p:p+8])[0]; p+=8; O.append((sz,fm,co[:nd],ad))
    return lv,O
def fajl(u):
    q=rng(u,[(0,65536)])
    if q is None: return None
    b=q[0]
    # koren' dereva: uzel tipa 1 s naibol'shim urovnem v nachale fajla
    K=[m.start() for m in re.finditer(b'TREE\x01',b)]
    if not K: return None
    k=max(K,key=lambda i:b[i+5]); lv,E=uzel(b[k:k+3136],3); nz=2
    while lv>0:
        ad=[e[3] for e in E]; 
        if lv==1 or True:
            # vetvi, kotorye mogut soderzhat' nuzhnyj kusok: berem vse (ih nemnogo)
            q=rng(u,[(a,3136) for a in ad]); nz+=1
            if q is None: return None
            E2=[]; 
            for a in ad: l2,e2=uzel(q[a],3); E2+=e2
            E=E2; lv=l2
    return b,E,nz
class HF(io.RawIOBase):
    """fajl po HTTP: nachalo uzhe v pamyati, ostal'noe kuskami po 16 KB"""
    def __init__(s,u,b,n): s.u,s.b,s.n,s.p,s.c=u,b,n,0,{}
    def seekable(s): return True
    def readable(s): return True
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def tell(s): return s.p
    def readinto(s,m):
        a,e=s.p,min(s.n,s.p+len(m)); o=b''
        if e<=len(s.b): o=s.b[a:e]
        else:
            while a<e:
                k=a//16384
                if k not in s.c:
                    q=rng(s.u,[(k*16384,min(16384,s.n-k*16384))]); s.c[k]=q[k*16384]
                x=min(e,(k+1)*16384); o+=s.c[k][a-k*16384:x-k*16384]; a=x
        s.p+=len(o); m[:len(o)]=o; return len(o)
def dlina(u):
    r=ses().get(u,headers=dict(UA,Range='bytes=0-0'),timeout=(20,60)); return int(r.headers['Content-Range'].split('/')[1])
def atr(u,b):
    """fch1, foff, tsamp, tstart, razmery kuska iz shapki cherez h5py (sami dannye ne trogayutsya)"""
    f=h5py.File(HF(u,b,dlina(u)),'r'); d=f['data']; a=d.attrs; return float(a['fch1']),float(a['foff']),float(a['tsamp']),float(a['tstart']),d.shape,d.chunks
def raspak(C,T,cf,ct):
    f=h5py.File(io.BytesIO(),'w'); d=f.create_dataset('d',(T,1,cf),'<f4',chunks=(ct,1,cf),**hdf5plugin.Bitshuffle(nelems=0,cname='lz4'))
    for t,(fm,c) in C.items(): d.id.write_direct_chunk((t,0,0),c,fm)
    return d[:,0,:]
def zapis(u):
    r=fajl(u)
    if r is None: return None
    b,E,nz=r
    fch,fo,ts,t0,sh,(ct,_,cf)=atr(u,b); j=int((F0-fch)/fo); jb=j//cf*cf; W=sorted([(e[2][0],e[3],e[0],e[1]) for e in E if e[2][2]==jb]); q=rng(u,[(a,n) for _,a,n,_ in W])
    if q is None: return None
    X=raspak({t:(fm,q[a]) for t,a,n,fm in W},sh[0],cf,ct); return dict(fch=fch+fo*jb,fo=fo,t0=t0,ts=ts,n=len(W),sr=X.mean(0),me=np.median(X,0),nz=nz+1)
def seans(z):
    try:
        R=[zapis(u) for u in z['u']]
        if any(r is None for r in R): return z['id'],None,'net'
        return z['id'],dict(fch=[r['fch'] for r in R],fo=R[0]['fo'],t0=[r['t0'] for r in R],sr=np.stack([r['sr'] for r in R]).astype(np.float32),me=np.stack([r['me'] for r in R]).astype(np.float32)),''
    except Exception as e: return z['id'],None,repr(e)[:150]
if __name__=='__main__':
    L=json.load(open(sys.argv[1])); vy=sys.argv[2]; os.makedirs(vy,exist_ok=True); L=[z for z in L if not os.path.exists(f"{vy}/{z['id']}.npz")]; t0=time.time(); ne=0; print('seansov',len(L),flush=True)
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(sys.argv[3]),maxtasksperchild=30) as ex:
        for k,(i,r,e) in enumerate(ex.imap_unordered(seans,L)):
            if r is None: ne+=1; print('OSH',i,e,flush=True)
            else: np.savez(f'{vy}/{i}.npz',**r)
            if k%20==0: print(time.strftime('%H:%M:%S'),k+1,len(L),'oshibok',ne,'ost min',round((time.time()-t0)/60/(k+1)*(len(L)-k-1)),flush=True)
    print('KONEC',flush=True)
