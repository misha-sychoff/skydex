# N320 paraL.py <pary.parquet> <papka> <processov> <ochered'> [plitok na paru, 0 = vse] : pary LROC NAC (EDR, pds.mcp.nasa.gov) -> plitki 512x512, kak para316b
import os,sys,time,json,re,threading,numpy as np,pandas as pd,requests,warnings; warnings.filterwarnings('ignore')
import cv2; cv2.setNumThreads(1)
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
RM=1737400.; T=512; SH=448; BL='https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-2-edr/'; UA={'User-Agent':'python-requests (citizen astronomy research)'}
S=None
def adres(put): v,r=(put.split('/',1)[1] if put.startswith('LRO-L') else put).split('/',1); return BL+v.replace('LROLRC_1','LROLRC_0')+'/'+r.replace('C.IMG','E.IMG')
def vzyat(u,a,b):
    global S
    if S is None: S=requests.Session(); S.headers.update(UA)
    for po in range(5):
        with ZAM: time.sleep(PAUZA)
        try:
            r=S.get(u,headers={'Range':f'bytes={a}-{b}'},timeout=300)
            if r.status_code in(200,206): return r.content
            if r.status_code==429 or r.status_code==503:
                w=int(r.headers.get('Retry-After') or 600); open('/dev/shm/STOP429','w').write(str(time.time()+w)); raise RuntimeError('429 '+str(w))
            if r.status_code==404: return None
        except RuntimeError: raise
        except Exception: pass
        time.sleep(3+4*po)
    return None
def etiketka(b):
    t=b.decode('latin1'); g=lambda k:(re.search(k+r'\s*=\s*([^\r\n]+)',t) or [None,''])[1].strip(); sp=lambda k:[float(x) for x in g(k).strip('()').split(',')]; rb=int(g('RECORD_BYTES')); return dict(of=(int(g(r'\^IMAGE'))-1)*rb,n=int(g(r'    LINES')),w=int(g('LINE_SAMPLES')),bits=int(g('SAMPLE_BITS')),x=sp('LRO:XTERM'),m=sp('LRO:MTERM'),b=sp('LRO:BTERM'))
def razzhat(h):
    """tablica 256 -> DN12"""
    y=np.arange(256.); o=np.zeros(256); lo=[h['m'][i]*h['x'][i]+h['b'][i] for i in range(5)]
    for i in range(5):
        hi=lo[i+1] if i<4 else 1e9; k=(y>=lo[i])&(y<hi)
        if h['m'][i]>0: o[k]=(y[k]-h['b'][i])/h['m'][i]
    return o.astype(np.float32)
EHO=.326
def strip(r,la0,la1,zap=900.):
    """chast' snimka mezhdu shirotami la0<la1 (+zapas, m) -> (float32 yarkost', l0, h)"""
    u=adres(r['put']); b=vzyat(u,0,7999)
    if b is None: return None
    h=etiketka(b); ua=(r['ULa']+r['URa'])/2; la=(r['LLa']+r['LRa'])/2; f=sorted(((x-ua)/(la-ua) for x in(la0,la1))); m=zap/(abs(la-ua)*30323.)
    l0=int(np.clip((f[0]-m)*h['n'],0,h['n'])); l1=int(np.clip((f[1]+m)*h['n'],0,h['n']))
    if l1-l0<700: return None
    b=vzyat(u,h['of']+l0*h['w'],h['of']+l1*h['w']-1)
    if b is None or len(b)<(l1-l0)*h['w']: return None
    a=np.frombuffer(b,np.uint8)[:(l1-l0)*h['w']].reshape(l1-l0,h['w']); d=razzhat(h)[a]; w=h['w']; ob=slice(4,36) if w>3000 else slice(2,18)   # zakrytye ot sveta stolbcy
    for c in(0,1): q=d[:,ob][:,c::2]; d[:,c::2]-=np.median(q) if q.size else 0
    # eho: dolya predydushchego chteniya togo zhe kanala (2 stolbca)
    if EHO>0:
        k=EHO; 
        for c in range(2,w): d[:,c]=(d[:,c]-0*d[:,c-2])
    s=d[::16]; km=np.median(s,0); g=np.convolve(np.pad(km,30,mode='edge'),np.ones(61)/61,'valid'); z=np.where((km>2)&(g>2),km/np.maximum(g,1e-3),1.); z=np.clip(z,.6,1.6); d/=z[None]; kr=(62,24) if w>3000 else (31,12); d[:,:kr[0]]=0; d[:,w-kr[1]:]=0
    return np.maximum(d,0),l0,h
def okno(r,st,X0,Y0,dx,dy,W,H):
    """polosa -> karta (X vostok = RM*dolgota, Y sever = RM*shirota), float32, 0 = net"""
    d,l0,h=st; n,w=h['n'],h['w']; la,lo=np.radians(r['CLa']),np.radians(r['CLo']); c=np.cos(la)
    # os' linij: iz dlinnoj storony; os' stolbcov: perpendikulyar, znak iz uglov, shag iz RESOLUTION
    dlon=lambda a,b:(a-b+180)%360-180
    V=np.array([(dlon(r['LLo'],r['ULo'])+dlon(r['LRo'],r['URo']))/2*c,(r['LLa']-r['ULa']+r['LRa']-r['URa'])/2])*np.pi/180*RM; L=np.hypot(*V); el=V/L; U=np.array([(dlon(r['URo'],r['ULo'])+dlon(r['LRo'],r['LLo']))/2*c,(r['URa']-r['ULa']+r['LRa']-r['LLa'])/2])*np.pi/180*RM; es=np.array([-el[1],el[0]]); es=es*np.sign(es@U); ps=r['res']*(5064/w if w<3000 and r['res']<r['pw']*.75 else 1.); pl=L/n
    # karta (x_m,y_m ot centra) <-> (stolbec,liniya): p = c0 + es*ps*(s-w/2) + el*pl*(l-n/2)
    xc=lambda X:(X-RM*lo)*c; A=np.array([[es[0]*ps,el[0]*pl],[es[1]*ps,el[1]*pl]]); Ai=np.linalg.inv(A)
    # kartochka (ix,iy) -> metry: x=((X0+(ix+.5)dx)-RM*lo)*c ; y=(Y0-(iy+.5)dy)-RM*la
    lw=(X0-RM*lo); lw=(lw+np.pi*RM)%(2*np.pi*RM)-np.pi*RM; x0=(lw+.5*dx)*c; y0=Y0-.5*dy-RM*la; M=np.zeros((2,3)); M[:,0]=Ai@np.array([dx*c,0.]); M[:,1]=Ai@np.array([0.,-dy]); M[:,2]=Ai@np.array([x0,y0])+np.array([w/2.-.5,n/2.-.5-l0])
    f=dy/ps
    if f>1.3: d=cv2.blur(d,(3,1))
    return cv2.warpAffine(d,M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
from para_obshch import u8,filtr,grubo
def para(p):
    t0=time.time(); im=f"{p['id_a'][:-4]}__{p['id_b'][:-4]}"; O=[]
    try:
        while len([f for f in os.listdir(OUT) if f.endswith('.gotov.npz')])>=OCH: time.sleep(2)
        if os.path.exists('/dev/shm/STOP429') and time.time()<float(open('/dev/shm/STOP429').read()): return im,'zhdem 429',0,0
        ra={k[2:]:v for k,v in p.items() if k.startswith('a_')}; rb={k[2:]:v for k,v in p.items() if k.startswith('b_')}; la0,la1=p['la0'],p['la1']; A=strip(ra,la0,la1); B=strip(rb,la0,la1); td=time.time()-t0
        if A is None or B is None: return im,'net fajla',0,round(td,1)
        fi=np.radians((la0+la1)/2); dy=float(np.clip(max(ra['res'],rb['res']),.8,1.8)); dx=dy/np.cos(fi); x0,x1,y0,y1=[RM*np.radians(z) for z in(p['lo0'],p['lo1'],la0,la1)]; W=int((x1-x0)/dx)+1; Hv=int((y1-y0)/dy)+1; nk=max(1,int(np.ceil(Hv/7168))); hk=int(np.ceil(Hv/nk)); rn=np.random.default_rng(abs(hash(im))%2**32); nt=0
        if W>9000: return im,'shiroka',0,0
        for q in range(nk):
            H=min(hk+64,Hv-q*hk); Y0=y1-q*hk*dy
            if H<600: continue
            a=okno(ra,A,x0,Y0,dx,dy,W,H); b=okno(rb,B,x0,Y0,dx,dy,W,H)
            if (a>0).mean()<.05 or (b>0).mean()<.05: continue
            sy,sx,z=grubo(a,b)
            if z<9: O.append((q,'nesovm',round(z,1))); continue
            L=[]; va=a>0; vb=b>0; I_=lambda v: cv2.integral(v.astype(np.uint8)); Ia,Ib=I_(va),I_(vb); f=lambda I,y,x:(int(I[y+T,x+T])-int(I[y,x+T])-int(I[y+T,x])+int(I[y,x]))/T/T
            for y in range(0,H-T+1,SH):
                for x in range(0,W-T+1,SH):
                    yb,xb=y+sy,x+sx
                    if yb<0 or xb<0 or yb+T>H or xb+T>W: continue
                    if f(Ia,y,x)>.5 and f(Ib,yb,xb)>.5: L.append((y,x))
            if NPL and len(L)>NPL: L=[L[i] for i in sorted(rn.choice(len(L),NPL,replace=False))]
            for c in range(0,len(L),160):
                M=L[c:c+160]; fo=f'{OUT}/{im}__{q}_{c}'; np.savez(fo+'.wrk',A=u8([a[y:y+T,x:x+T] for y,x in M]),B=u8([b[y+sy:y+sy+T,x+sx:x+sx+T] for y,x in M]),yx=np.array(M),geo=np.array([x0,Y0,dx,dy,sy,sx,z])); os.replace(fo+'.wrk.npz',fo+'.gotov.npz')
            nt+=len(L); O.append((q,len(L),round(z,1),sy,sx))
        return im,'ok',O,round(time.time()-t0,1),round(td,1)
    except Exception as e: return im,repr(e)[:160],O,round(time.time()-t0,1)
ZAM=threading.Lock(); PAUZA=0.
def nach(o,k,n,z,pz):
    global OUT,OCH,NPL,ZAM,PAUZA; OUT,OCH,NPL,ZAM,PAUZA=o,k,n,z,pz
if __name__=='__main__':
    from multiprocessing import get_context
    P=pd.read_parquet(sys.argv[1]); o=sys.argv[2]; os.makedirs(o,exist_ok=True); lg=os.environ.get('GOT') or o.rstrip('/')+'_gotovo.jsonl'; got=set(); cx=get_context('spawn')
    if os.path.exists(lg):
        for l in open(lg): got.add(json.loads(l)[0])
    D=[d for d in P.to_dict('records') if f"{d['id_a'][:-4]}__{d['id_b'][:-4]}" not in got]; print('par',len(D),flush=True); t0=time.time(); F=open(lg,'a'); pl=0
    with cx.Pool(int(sys.argv[3]),initializer=nach,initargs=(o,int(sys.argv[4]),int(sys.argv[5]) if len(sys.argv)>5 else 0,cx.Lock(),float(os.environ.get('PAUZA','.35'))),maxtasksperchild=20) as pool:
        for i,r in enumerate(pool.imap_unordered(para,D,chunksize=1)):
            if r[1]!='zhdem 429': F.write(json.dumps(r)+'\n'); F.flush()
            if i%5==0: print(time.strftime('%H:%M:%S'),i+1,'iz',len(D),r[0],r[1],str(r[2])[:120],r[3:],'ostalos min',round((time.time()-t0)/60*(len(D)-i-1)/(i+1)),flush=True)
    open(o.rstrip('/')+'_KONEC','w').write('1'); print('KONEC',flush=True)
