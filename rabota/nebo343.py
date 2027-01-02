# PRAVKA Fable 2.01.2027: navedeniya() - kuchki uglov vmesto okrugleniya po setke 3 gradusa (sm. stroku opisaniya funkcii). Ostal'noe bez izmenenij.
# N343 nebo343.py : karta neba so vremenem na obychnyh yadrah. odin process = odin kusok neba celikom: skachat' kadry, razzhat', razlozhit', najti sobytiya
# python3 nebo343.py <spisok.json> <papka> <nachalo> <konec> <processov> [vlozh=1/0] [potokov=8]
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,re,json,time,glob,ctypes,threading,queue,warnings,numpy as np,requests; warnings.filterwarnings('ignore')
from scipy.ndimage import uniform_filter,maximum_filter,median_filter
T_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,T_)
B='https://stpubdata.s3.us-east-1.amazonaws.com/'; PR='panstarrs/ps1/public/rings.v3.skycell/'; BN='grizy'; BAD=np.float32(-1e30); BADT=-9e29
PLOHO=1|2|4|8|16|32|64|256|8192; MYAGKO=128|512|1024|2048|16384
LB=ctypes.CDLL(os.path.join(T_,'nebo.so')); c_=ctypes; VP=c_.c_void_p; I_=c_.c_int; L_=c_.c_int64; F_=c_.c_float
LB.dekod.argtypes=[VP,L_,L_,L_,I_,VP,L_,L_,L_,I_,I_,I_,I_,I_,I_,F_,F_,I_,I_,I_,VP,VP,VP]; LB.dekod.restype=I_
LB.kletki.argtypes=[VP,I_,I_,I_,I_,I_,VP,VP]; LB.vychest.argtypes=[VP,I_,I_,VP,I_,I_,F_]; LB.mediany.argtypes=[VP,I_,I_,I_,VP,I_,VP]; LB.stopka.argtypes=[VP,I_,I_,VP,I_,VP,I_,I_,VP,VP,VP,VP]
LB.sid_yark.argtypes=[VP,VP,I_,I_,I_,VP,I_,VP,VP,I_,VP,I_,VP,I_,I_,VP,VP,VP,VP,VP,VP,VP,VP,F_,F_]; LB.sid_yark.restype=I_; LB.sid_bled.argtypes=[VP,VP,I_,I_,I_,VP,VP,VP,I_,VP,I_,I_,VP,VP,VP,VP]
LB.psfkadr.argtypes=[VP,VP,I_,I_,VP,VP,VP,VP,I_,I_,I_,VP,VP]; LB.v_epohu.argtypes=[VP,VP,F_,L_,VP,VP,VP,VP]; LB.okna.argtypes=[VP,VP,VP,VP,I_,I_,I_,VP,VP,I_,VP,F_,F_,F_,I_,I_,VP,VP,VP,VP,VP,VP]; LB.okna.restype=I_
LB.v_noch.argtypes=[VP,VP,F_,L_,VP,VP,VP,VP]; LB.piki_noch.argtypes=[VP,VP,VP,VP,I_,I_,VP,F_,F_,F_,I_,I_,VP,VP,VP,VP]; LB.piki_noch.restype=I_
def p(a): return a.ctypes.data
def sm(a,*i): return a.ctypes.data+int(np.ravel_multi_index(i+(0,)*(a.ndim-len(i)),a.shape))*a.itemsize
LOC=threading.local()
def ses():
    if not hasattr(LOC,'s'): LOC.s=requests.Session(); LOC.s.headers['User-Agent']='python-requests (citizen astronomy research)'; LOC.s.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=2,max_retries=3))
    return LOC.s
def vzyat(u,n=5):
    """fajl celikom v bufer s zapasom 64 bajta; (bufer, dlina). pryamoe chtenie vdvoe deshevle requests"""
    import http.client
    for k in range(n):
        try:
            c=getattr(LOC,'c',None)
            if c is None: c=LOC.c=http.client.HTTPSConnection('stpubdata.s3.us-east-1.amazonaws.com',timeout=90)
            c.request('GET','/'+u,headers={'User-Agent':'python-requests (citizen astronomy research)'}); r=c.getresponse(); L=int(r.headers.get('Content-Length',0))
            if r.status!=200: r.read(); raise IOError(r.status)
            b=bytearray(L+64); m=memoryview(b); q=0
            while q<L:
                e=r.readinto(m[q:L])
                if not e: break
                q+=e
            r.read(); m.release()
            if q==L: return b,L
            raise IOError('obryv')
        except Exception:
            try: LOC.c.close()
            except Exception: pass
            LOC.c=None
        time.sleep(.7+1.5*k)
    return None
def spisok(c,s):
    for k in range(6):
        try: t=ses().get(B,params={'list-type':'2','prefix':f'{PR}{c}/{s:03d}/','max-keys':'1000'},timeout=60).text; return [a for a in re.findall(r'<Key>([^<]+)</Key>',t) if re.search(r'\.wrp\.[grizy]\.\d+_\d+\.fits$',a)]
        except Exception: time.sleep(1+2*k)
    return []
def zagolovok(b):
    def odin(o):
        d={}
        while True:
            bl=b[o:o+2880]
            if len(bl)<2880: return None,None
            bl=bl.decode('latin1')
            for i in range(0,2880,80):
                c=bl[i:i+80]
                if c[:8]=='END     ': return d,o+2880
                j=c.find('=')
                if j>0: k=c[:j].replace('HIERARCH','').strip(); v=c[j+1:]; v=(v[v.find("'")+1:v.rfind("'")] if "'" in v else v.split('/')[0]).strip(); d.setdefault(k,v)
            o+=2880
    d,o=odin(0); return odin(o)
def kadr(u,g=4,ri=None,rm=None):
    ri=ri or vzyat(u); rm=rm or vzyat(u.replace('.fits','.mask.fits'))
    if ri is None or rm is None: return None,'set'
    try:
        (ri,nri),(rm,nrm)=ri,rm; H,o=zagolovok(ri); M,om=zagolovok(rm); ny,nx,w,wm=int(H['NAXIS2']),int(H['ZNAXIS1']),int(H['NAXIS1']),int(M['NAXIS1'])
        if not(H['ZCMPTYPE']=='RICE_1' and int(H['ZTILE1'])==nx and M['ZCMPTYPE']=='GZIP_1' and int(M['ZNAXIS1'])==nx and int(M['NAXIS2'])==ny): return None,'szhatie'
        gy,gx=ny//g,nx//g; X=np.empty((gy,gx),np.float32); V=np.empty((gy,gx),np.uint8); F=np.empty((gy,gx),np.uint8); a=np.frombuffer(ri,np.uint8); b=np.frombuffer(rm,np.uint8); z=lambda k,d: int(float(H.get(k,d)))
        r=LB.dekod(p(a),nri,o,o+z('THEAP',w*ny),w,p(b),nrm,om,om+int(float(M.get('THEAP',wm*ny))),wm,2 if int(M['ZBITPIX'])==16 else 1,int(float(M.get('BZERO',0))),ny,nx,z('ZBLANK',H.get('BLANK',-99999)),float(H.get('BSCALE',1)),float(H.get('BZERO',0)),g,PLOHO,MYAGKO,p(X),p(V),p(F))
        if r: return None,f'dekod {r}'
        ok=float((X>BADT).mean())
        if ok<.03: return None,'pusto'
        ky,kx=max(1,gy//RZ[g]['kl']),max(1,gx//RZ[g]['kl']); gm=np.empty((ky,kx),np.float32); gs=gm.copy(); LB.kletki(p(X),gy,gx,ky,kx,RZ[g]['sh'],p(gm),p(gs)); k_=gm>BADT
        if not k_.any(): return None,'net fona'
        for A in (gm,gs): A[~k_]=np.median(A[k_])
        gm=np.ascontiguousarray(median_filter(gm,3)); gs=np.ascontiguousarray(median_filter(gs,3)); h=lambda k,d=0.: float(H.get(k,d)); k=10**(-.4*(h('FPA.ZP')-23.9))/h('EXPTIME'); LB.vychest(p(X),gy,gx,p(gm),ky,kx,k); gs*=k
        if not np.isfinite(k) or not (gs>0).all(): return None,'shum'
        return (X,F,gs),dict(f=re.search(r'\.wrp\.([grizy])\.',u).group(1),mjd=h('MJD-OBS'),exp=h('EXPTIME'),zp=h('FPA.ZP'),see=h('CHIP.SEEING')*.25,k=k,gain=h('CELL.GAIN'),ok=ok,fon=float(np.median(gm)),am=h('AIRMASS'),pa=h('FPA.POSANGLE'),crval=(h('CRVAL1'),h('CRVAL2')),crpix=(h('CRPIX1'),h('CRPIX2')),n=(ny,nx),reg=H.get('FPA.COMMENT','')[:40],im=u.split('/')[-1],mb=(nri+nrm)/1e6)
    except Exception as e: return None,repr(e)[:80]
RZ={4:dict(rb=4,ap=7,f5=5,t7=7,tp=3,ty=15,kl=48,sh=2),3:dict(rb=5,ap=9,f5=7,t7=9,tp=5,ty=21,kl=64,sh=3),2:dict(rb=7,ap=13,f5=9,t7=13,tp=5,ty=31,kl=96,sh=5)}
def moffat1(fw,dx,dy,n,be=3.):
    a=fw/2/np.sqrt(2**(1/be)-1); o=5; v=(np.arange(n*o)+.5)/o-n//2-.5; X,Y=np.meshgrid(v,v); return ((1+((X-dx)**2+(Y-dy)**2)/a**2)**-be).reshape(n,o,n,o).mean((1,3))
def psf7(fw): q=moffat1(fw,0,0,7); return q/q.sum()
def rang2(P): u,s,v=np.linalg.svd(P); a=(u[:,:2]*s[:2]).T; b=v[:2]; return ((a+a[:,::-1])/2).astype(np.float32).copy(),((b+b[:,::-1])/2).astype(np.float32).copy()  # simmetrichnye
SDV=[(a*.2,b*.2) for a in range(-4,5) for b in range(-4,5)]; PK={}
def setka(fw,n=11):
    k=round(fw*50)
    if k not in PK: f=max(k,20)/50; nor=moffat1(f,0,0,n).mean()*n*n; PK[k]=np.array([moffat1(f,dx,dy,n)/nor for dy,dx in SDV],np.float32)
    return PK[k]
def sezony(t,r=90):
    o=np.argsort(t); s=np.zeros(len(t),np.int32); a=0
    for i,j in zip(o[:-1],o[1:]): a+=t[j]-t[i]>r; s[j]=a
    return s
def navedeniya(kad,shir=1.5):
    """polozhenie kamery = pole i ugol povorota. Ugly odnogo polya sobirayutsya v kuchki (sosedi blizhe shir gradusov, po krugu), a ne okruglyayutsya po setke 3 gradusa:
    dva pochti ravnyh ugla po raznye storony granicy setki (4.4 i 4.6; 179.9 i -179.9) bol'she ne schitayutsya raznymi polozheniyami"""
    P={}; o=np.zeros(len(kad),int)
    for i,k in enumerate(kad): m=re.search(r'ps1_\d+_\d+',k['reg']); P.setdefault(m.group(0) if m else k['reg'][:30],[]).append(i)
    n=0
    for pole,I in P.items():
        a=np.array([kad[i]['pa']%360. for i in I]); j=np.argsort(a); d=np.diff(np.r_[a[j],a[j][0]+360.]); g=np.r_[0,np.cumsum(d[:-1]>shir)]
        if d[-1]<=shir and g[-1]>0: g[g==g[-1]]=0   # konec kruga smykaetsya s nachalom
        u={v:q for q,v in enumerate(dict.fromkeys(g.tolist()))}
        for jj,gg in zip(j,g): o[I[jj]]=n+u[int(gg)]
        n+=len(u)
    _,o=np.unique(o,return_inverse=True); p=[]; [p.append(v) for v in o if v not in p]; r={v:q for q,v in enumerate(p)}; return np.array([r[v] for v in o])
def epohi(ti,mx=11):
    g=np.diff(ti); ep=np.r_[0,np.cumsum(g>2.5)].astype(int)
    while ep.max()+1>mx: k=np.flatnonzero(np.diff(ep)>0); j=k[np.argmin(g[k])]; ep[j+1:]-=1
    return ep
def nebo(kad,y,x,g=4):
    x0,y0=kad[0]['crpix']; c=(g+1)/2; xi=-(g*x+c-x0)*.25/3600*np.pi/180; et=(g*y+c-y0)*.25/3600*np.pi/180; D0=np.radians(kad[0]['crval'][1]); rho=np.maximum(np.hypot(xi,et),1e-12); c_=np.arctan(rho); de=np.arcsin(np.cos(c_)*np.sin(D0)+et*np.sin(c_)*np.cos(D0)/rho); ra=kad[0]['crval'][0]+np.degrees(np.arctan2(xi*np.sin(c_),rho*np.cos(D0)*np.cos(c_)-et*np.sin(D0)*np.sin(c_))); return ra%360,np.degrees(de)
SNT=None
def snt():
    """vse izvestnye vspyshki 2009-2026: ra, de, mjd, nomer stroki obshchego spiska"""
    import lzma
    b=lzma.decompress(open(os.path.join(T_,'snm.xz'),'rb').read()); n=len(b)//12; q=np.frombuffer(b,np.uint8); d=np.cumsum(np.frombuffer(b[:4*n],'<i4').astype(np.int64)); f=lambda k: sum(q[k+i*n:k+(i+1)*n].astype(np.int64)<<(8*i) for i in range(3)); return f(4*n)/36000.,d/36000.,np.frombuffer(b[7*n:9*n],'<u2').astype(float),f(9*n)
def mesta(kad,H,W,g):
    global SNT
    if SNT is None: SNT=snt()
    ra,de,_,nom=SNT; R0,D0=map(np.radians,kad[0]['crval']); a,b_=np.searchsorted(de,[np.degrees(D0)-3.2,np.degrees(D0)+3.2]); ra,de,nom=ra[a:b_],de[a:b_],nom[a:b_]; x0,y0=kad[0]['crpix']; r,d=np.radians(ra),np.radians(de); q=np.sin(D0)*np.sin(d)+np.cos(D0)*np.cos(d)*np.cos(r-R0); k=.25/3600*np.pi/180; c=(g+1)/2
    with np.errstate(all='ignore'): xi=np.cos(d)*np.sin(r-R0)/q; et=(np.cos(D0)*np.sin(d)-np.sin(D0)*np.cos(d)*np.cos(r-R0))/q
    x=(x0-xi/k-c)/g; y=(y0+et/k-c)/g; j=np.flatnonzero((q>.9)&(x>8)&(x<W-9)&(y>8)&(y<H-9)); return nom[j],y[j],x[j]
class Kusok:
    """odin kusok neba v pamyati"""
    def __init__(s,y,g=4,pot=8,U=None):
        t0=time.time(); s.y=y; s.g=g; s.z=RZ[g]; U=spisok(y['c'],y['s']) if U is None else U; s.osh=[]; s.kad=[]; s.Y=None; zamok=threading.Lock(); q=queue.Queue(); [q.put(u) for u in U]; n=len(U); GS=[]
        def rab():
            while True:
                try: u=q.get_nowait()
                except queue.Empty: return
                o,m=kadr(u,g)
                with zamok:
                    if o is None: s.osh.append((u.split('/')[-1],m)); continue
                    if s.Y is None: s.H,s.W=o[0].shape; s.Y=np.empty((n,s.H,s.W),np.float32); s.Fl=np.empty((n,s.H,s.W),np.uint8)
                    i=len(s.kad); s.kad.append(m); GS.append(o[2])
                s.Y[i]=o[0]; s.Fl[i]=o[1]
        P=[threading.Thread(target=rab) for _ in range(pot)]; [a.start() for a in P]; [a.join() for a in P]; s.N=len(s.kad); s.t1=time.time()-t0
        if s.N<8: raise ValueError(f'kadrov {s.N}')
        s.Y=s.Y[:s.N]; s.Fl=s.Fl[:s.N]; s.gs=np.ascontiguousarray(np.stack(GS)); s.ky,s.kx=s.gs.shape[1:]; s.b=np.array([BN.index(k['f']) for k in s.kad],np.int32); s.t=np.array([k['mjd'] for k in s.kad]); s.see=np.array([k['see'] for k in s.kad])*4/g; s.gk=np.array([k['k']/max(k['gain'],.3) for k in s.kad],np.float32); s.c1=np.ones(s.N,np.float32); s.sez=sezony(s.t); s.gn=navedeniya(s.kad); s.nb=[int((s.b==c).sum()) for c in range(5)]; s.mb=sum(k['mb'] for k in s.kad)
    def stopki(s):
        s.med=np.zeros((5,s.H,s.W),np.float32); s.S0=np.zeros_like(s.med); s.S1=np.zeros_like(s.med)
        for c in range(5):
            I=np.flatnonzero(s.b==c).astype(np.int32)
            if len(I): LB.mediany(p(s.Y),s.N,s.H,s.W,p(I),len(I),sm(s.med,c)); LB.stopka(p(s.Y),s.H,s.W,p(I),len(I),p(s.gs),s.ky,s.kx,p(s.c1),sm(s.med,c),sm(s.S0,c),sm(s.S1,c))
    def sgr(s,i,y,x):
        G=s.gs[i]; fy=np.clip((y+.5)*s.ky/s.H-.5,0,s.ky-1); fx=np.clip((x+.5)*s.kx/s.W-.5,0,s.kx-1); j=np.minimum(fy.astype(int),max(s.ky-2,0)); k=np.minimum(fx.astype(int),max(s.kx-2,0)); fy=fy-j; fx=fx-k; j1=np.minimum(j+1,s.ky-1); k1=np.minimum(k+1,s.kx-1); return (G[j,k]*(1-fx)+G[j,k1]*fx)*(1-fy)+(G[j1,k]*(1-fx)+G[j1,k1]*fx)*fy
    def kalib(s):
        ap=s.z['ap']; d=np.arange(-(ap//2),ap//2+1)
        for c in range(5):
            I=np.flatnonzero(s.b==c)
            if not len(I): continue
            M=s.med[c]; B7=uniform_filter(M,ap)*ap**2; g0=np.median(s.gs[I])*.5; j=(M==maximum_filter(M,ap))&(B7>60*ap*g0)&(B7<2e4); j[:9]=j[-9:]=False; j[:,:9]=j[:,-9:]=False; y,x=np.nonzero(j)
            if len(y)>3000: k=np.random.default_rng(1).choice(len(y),3000,replace=False); y,x=y[k],x[k]
            if len(y)<12: continue
            b7=B7[y,x]
            for i in I:
                a=s.Y[i][y[:,None,None]+d[:,None],x[:,None,None]+d]; ok=(a>BADT).all((1,2))&(b7>60*ap*s.sgr(i,y,x))
                if ok.sum()<12: continue
                q=float(np.clip(1/np.clip(np.median(a[ok].sum((1,2))/b7[ok]),.3,3.),.3,3.)); Yi=s.Y[i]; m=Yi>BADT; np.multiply(Yi,np.float32(q),out=Yi,where=m); s.gs[i]*=q; s.gk[i]*=q; s.kad[i]['c']=q
    def razlozhit(s,K=12,np_=14000,it_=9,seed=0):
        H,W,N=s.H,s.W,s.N; K=min(K,max(2,N//8)); s.K=K; est=np.array(s.nb)>0; T=np.where(s.S0>0,s.S1/np.maximum(s.S0,1e-12),0.).astype(np.float32); sb=np.array([1/np.sqrt(np.median(s.S0[c][::3,::3][s.S0[c][::3,::3]>0])) if est[c] and (s.S0[c][::3,::3]>0).any() else 1e9 for c in range(5)]); wb=np.where(est&(sb<1e8),1/sb**2,0.); Tr=np.tensordot((wb/wb.sum()).astype(np.float32),T,(0,0)).astype(np.float32); srn=1/np.sqrt(wb.sum()); den=uniform_filter(np.maximum(Tr,0),s.z['f5'],mode='constant'); cb=np.empty_like(T)
        for c in range(5): cb[c]=np.where(den>srn*.8,np.clip(uniform_filter(np.maximum(T[c],0),s.z['f5'],mode='constant')/np.maximum(den,srn*.5),.02,8),1.)
        g=np.array([np.median(G) for G in s.gs],np.float32); s.g_=g; gb=np.array([np.median(g[s.b==c]) if est[c] else 1e9 for c in range(5)],np.float32); sn=(T/gb[:,None,None]>12).sum(0); j=np.flatnonzero(((sn>=min(3,int(est.sum())))&(Tr<8000)).ravel()); rng=np.random.default_rng(seed); j=np.sort(rng.choice(j,min(np_,len(j)),replace=False)); s.nj=len(j); onb=np.zeros((N,5)); onb[np.arange(N),s.b]=1; yy,xx=j//W,j%W
        if len(j)>200:
            Y=np.stack([s.Y[i].ravel()[j] for i in range(N)]).astype(np.float64); ok=Y>BADT; sg=np.stack([s.sgr(i,yy,xx) for i in range(N)]); tb=T.reshape(5,-1)[:,j][s.b]; tr=np.maximum(Tr.ravel()[j],1e-3); m=cb.reshape(5,-1)[:,j][s.b]*tr; D=np.where(ok,(Y-tb)/m,0.); V=sg**2+np.maximum(tb,0)*s.gk[:,None]; Wt=np.where(ok&(np.abs(D)<.7),1/(V/m**2+1e-4),0.)
            no=np.maximum(onb.sum(0),1); D0=np.where(Wt>0,D,0.); D0=D0-onb@((onb.T@D0)/np.maximum(onb.T@(Wt>0),1)); wn=np.sqrt(Wt.mean(0)); U_=np.linalg.svd((D0*wn)@(D0*wn).T)[0]; A=U_[:,:K]
            def nor(A): A=A-onb@((onb.T@A)/no[:,None]); return np.linalg.qr(A)[0]*np.sqrt(N)
            A=nor(A); reg=np.diag(np.r_[np.ones(5),np.full(K,25.)])
            def px(A): P=np.hstack([onb,A]); PP=(P[:,:,None]*P[:,None,:]).reshape(N,-1); G=(Wt.T@PP).reshape(-1,5+K,5+K)+reg; return np.linalg.solve(G,((Wt*D).T@P)[:,:,None])[:,:,0]
            for it in range(it_):
                Bt=px(A); R=Bt[:,5:]; E=D-onb@Bt[:,:5].T
                if it in (2,4,6): Wt=np.where(np.abs(E-A@R.T)*np.sqrt(Wt)<6,Wt,0.)
                RR=(R[:,:,None]*R[:,None,:]).reshape(len(R),-1); Mt=(Wt@RR).reshape(N,K,K)+1e-3*np.eye(K)*(Wt.sum(1).mean()*(R**2).mean()); A=nor(np.linalg.solve(Mt,((Wt*E)@R)[:,:,None])[:,:,0])
            s.tau=np.sqrt((px(A)[:,5:]**2).mean(0)).astype(np.float32); s.A=np.ascontiguousarray(A.astype(np.float32))
        else: s.tau=np.zeros(K,np.float32)+1e-6; s.A=np.zeros((N,K),np.float32)
        s.T,s.Tr,s.cb,s.sb=T,Tr,cb,sb; tm=maximum_filter(np.maximum(Tr,0),s.z['f5']); gm=float(np.median(g)); s.gmed=gm; yk=tm>1.1*float(np.median(gb[est])); s.dyark=float(yk.mean()); idx=np.flatnonzero(yk.ravel()).astype(np.int32); s.S=np.empty((N,H,W),np.uint16); yk8=np.ascontiguousarray(yk.astype(np.uint8)); ns=int(s.sez.max())+1; eps=1e-6/gm**2
        r_=LB.sid_yark(p(s.Y),p(s.S),N,H,W,p(idx),len(idx),p(s.b),p(s.sez),ns,p(s.A),K,p(s.gs),s.ky,s.kx,p(s.c1),p(s.gk),p(T),p(s.med),p(cb),p(tm),p(Tr),p(s.tau),gm,eps); assert r_==0,'K'; LB.sid_bled(p(s.Y),p(s.S),N,H,W,p(yk8),p(s.b),p(s.sez),ns,p(s.gs),s.ky,s.kx,p(s.c1),p(s.gk),p(T),p(s.med))
    def shtamp(s,I,y,x,r):
        d=np.arange(-r,r+1); Yg=(y[:,None,None]+d[:,None]); Xg=(x[:,None,None]+d); ii=np.asarray(I)[:,None,None,None]; R=s.Y[ii,Yg[None],Xg[None]]; S=s.S[ii,Yg[None],Xg[None]].view(np.float16).astype(np.float32); return R,S,R>BADT,Yg,Xg
    def lokalno(s,I,y,x,R=None,S=None,ok=None):
        """to zhe, chto psfkadr, no tol'ko v nuzhnyh mestah: potok i obratnaya oshibka [kadry, mesta]"""
        r=s.z['rb']; n_=2*r+1
        if R is None or R.shape[-1]<n_: R,S,ok,_,_=s.shtamp(I,y,x,r)
        else: k=(R.shape[-1]-n_)//2; c=slice(k,k+n_); R,S,ok=R[...,c,c],S[...,c,c],ok[...,c,c]
        d=np.arange(-r,r+1); yy=(y[:,None]+d); xx=(x[:,None]+d); kr=((yy>=4)&(yy<s.H-4))[:,:,None]&((xx>=4)&(xx<s.W-4))[:,None,:]; ok=ok&kr[None]; w=np.where(ok,1/np.maximum(S,1e-6)**2,0.).astype(np.float64); R=np.where(ok,R,0.); P=np.zeros((len(I),n_,n_)); P[:,r-3:r+4,r-3:r+4]=np.stack([psf7(s.see[i]) for i in I]); sw=w.sum((2,3)); sr=(w*R).sum((2,3)); P=P[:,None]; wP=(w*P).sum((2,3)); wPP=(w*P*P).sum((2,3)); wq=(w*R*P).sum((2,3)); det=sw*wPP-wP**2; n=ok.sum((2,3)); c=ok[:,:,r-1:r+2,r-1:r+2].sum((2,3)); g=(n>.6925*n_*n_)&(c>=8)&(det>1e-30); dd=np.where(g,det,1.); return np.where(g,(sw*wq-wP*sr)/dd,0.),np.where(g,np.sqrt(dd/np.maximum(sw,1e-30)),0.)*s.ic[np.asarray(I)][:,None]
    def poisk(s,por=7.,mk=3000):
        H,W=s.H,s.W; sr=s.sb; sn=np.where((np.array(s.nb)>0)[:,None,None],s.T/np.float32(sr)[:,None,None],-9).max(0); s.Tp=maximum_filter(sn,s.z['tp']); s.Ty=uniform_filter(sn,s.z['ty'],mode='constant'); Tr7=np.ascontiguousarray(maximum_filter(np.maximum(s.Tr,0),s.z['t7'])); rb=s.z['rb']; KR={}; s.ic=np.ones(s.N,np.float32); blk=128; a=np.empty((blk,W),np.float32); iw=np.empty((blk,W),np.float32); tem=s.Tr<1.5*s.gmed; out=[]
        for i in range(s.N):
            P=psf7(s.see[i]); KR[i]=rang2(P)+rang2(P*P); z=[]
            for y0 in range(20,H-40,max(1,(H-60)//8)): LB.psfkadr(sm(s.Y,i),sm(s.S,i),H,W,*[p(k) for k in KR[i]],y0,y0+10,rb,p(a),p(iw)); q=(a[:10]*iw[:10])[(iw[:10]>0)&tem[y0:y0+10]]; z.append(q[::3])
            z=np.concatenate(z); s.ic[i]=1/max(float(1.4826*np.median(np.abs(z))),.9) if len(z)>1000 else 1.
        No=[np.empty((H,W),np.float32) for _ in range(4)]; s.noch=[]
        def konec(J):
            if len(J)<2: return
            m_=400; py,px=np.empty(m_,np.int32),np.empty(m_,np.int32); ps,pm=np.empty(m_,np.float32),np.empty(m_,np.float32); n=LB.piki_noch(*[p(q) for q in No],H,W,p(Tr7),8.5,3.5,.5,12,m_,p(py),p(px),p(ps),p(pm)); k=min(n,m_)
            if k: s.noch.append((list(J),n,py[:k].astype(int),px[:k].astype(int),ps[:k].copy(),pm[:k].copy()))
        for se in range(int(s.sez.max())+1):
            I=np.flatnonzero(s.sez==se); I=I[np.argsort(s.t[I])]; mnogo=len(I)>=2; J=[]
            if mnogo: ep=epohi(s.t[I]); G=int(ep.max())+1; M=np.zeros((4,G,H,W),np.float32)
            for n_,i in enumerate(I):
                if J and s.t[i]-s.t[J[0]]>.6: konec(J); J=[]
                par=(n_+1<len(I) and s.t[I[n_+1]]-s.t[i]<.6) or bool(J)
                if par and not J: No[0][:]=0; No[1][:]=0; No[2][:]=1e9; No[3][:]=0
                if not (par or mnogo): continue
                for y0 in range(0,H,blk):
                    y1=min(H,y0+blk); LB.psfkadr(sm(s.Y,i),sm(s.S,i),H,W,*[p(k) for k in KR[i]],y0,y1,rb,p(a),p(iw)); nn=(y1-y0)*W
                    if mnogo: LB.v_epohu(p(a),p(iw),float(s.ic[i]),nn,*[sm(M,m,int(ep[n_]),y0) for m in range(4)])
                    if par: LB.v_noch(p(a),p(iw),float(s.ic[i]),nn,*[sm(q,y0) for q in No])
                if par: J.append(int(i))
            konec(J)
            if not mnogo: continue
            WW=[(a_,b_) for a_ in range(G) for b_ in range(a_+1,G+1) if ((ep>=a_)&(ep<b_)).sum()>=2]
            if not WW: continue
            wp=np.array([w[0] for w in WW],np.int32); wq=np.array([w[1] for w in WW],np.int32); py,px,pz,pw=(np.empty(2*mk,np.int32) for _ in range(4)); ps,pu=(np.empty(2*mk,np.float32) for _ in range(2)); n=LB.okna(sm(M,0),sm(M,1),sm(M,2),sm(M,3),G,H,W,p(wp),p(wq),len(WW),p(Tr7),por,.04,1.5,12,mk,p(py),p(px),p(pz),p(pw),p(ps),p(pu)); out.append((se,I,ep,WW,py[:n].astype(int),px[:n].astype(int),pz[:n].copy(),pw[:n].copy(),ps[:n].copy())); del M
        s.nc0=sum(len(o[4]) for o in out); return out
    def ocenit(s,out,L=(),ch=400):
        """forma tochki, soglasie kadrov i polozhenij kamery; te zhe priznaki, chto v kand343"""
        VS=[]; LF=[]; LE=[]; N=s.N; nan=np.nan
        for se,I,ep,WW,py,px,pz,pw,ps in out:
            gI=s.gn[I]; PS=np.stack([setka(s.see[i]) for i in I]); tt=s.t[I]; Wp=np.array([w[0] for w in WW]); Wq=np.array([w[1] for w in WW])
            for c0 in range(0,len(py),ch):
                y,x,zn,kw,S=py[c0:c0+ch],px[c0:c0+ch],pz[c0:c0+ch].astype(np.float64),pw[c0:c0+ch],ps[c0:c0+ch]; n=len(y); okn=(ep[:,None]>=Wp[kw][None])&(ep[:,None]<Wq[kw][None]); R,Sg,oi,Yg,Xg=s.shtamp(I,y,x,5); fy,iw=s.lokalno(I,y,x,R,Sg,oi); wy=iw*okn; z=zn*fy*wy; cn=np.zeros(n); mn=np.zeros(n); gF=[]; gE=[]
                for g in np.unique(gI):
                    J=gI==g; zj,wj=z[J],wy[J]; As=(zj*wj).sum(0); Bs=(wj**2).sum(0); n_=(wj>0).sum(0); Sn=As/np.sqrt(np.maximum(Bs,1e-20)); kx=zj.argmax(0); a_=np.arange(n); A1=As-(zj*wj)[kx,a_]; B1=Bs-(wj**2)[kx,a_]; r_=np.where(n_>=2,np.minimum(Sn,A1/np.sqrt(np.maximum(B1,1e-20))*1.3)>2.8,Sn>4.5); cn+=r_; mn+=r_&(n_>=2); gF.append(np.where(Bs>0,As/np.maximum(Bs,1e-20),0.)); gE.append(np.where(Bs>0,1/np.sqrt(np.maximum(Bs,1e-20)),np.inf))
                z3=(z>3).sum(0); nk=(wy>0).sum(0); kp=(z3>=2)&(((mn>=1)&(nk>=4))|((cn>=2)&(nk>=2)));
                if not kp.any(): continue
                q=np.flatnonzero(kp); y,x,zn,kw,S,okn,fy,wy,z,cn,mn,z3,nk=y[q],x[q],zn[q],kw[q],S[q],okn[:,q],fy[:,q],wy[:,q],z[:,q],cn[q],mn[q],z3[q],nk[q]; R,Sg,oi,Yg,Xg=R[:,q],Sg[:,q],oi[:,q],Yg[q],Xg[q]; gF,gE=np.stack(gF)[:,q],np.stack(gE)[:,q]; n=len(q); det=gF>3*gE
                with np.errstate(all='ignore'): Ft=np.nan_to_num(np.nanmedian(np.where(det,gF,nan),0)); inf=gE<Ft/3.5; vid=inf&(gF>.3*Ft); ni,nd=inf.sum(0),vid.sum(0)
                R0=np.where(oi,R,0.).astype(np.float64); S2=Sg.astype(np.float64); v=(oi&okn[:,:,None,None])/S2**2; sv=np.maximum(v.sum(0),1e-20); st=zn[:,None,None]*(R0*v).sum(0)/sv; wf=wy**2; Pm=np.einsum('ic,isyx->csyx',wf/np.maximum(wf.sum(0),1e-20),PS,optimize=True); st_=st-np.median(st.reshape(n,-1),1)[:,None,None]; cs=np.einsum('cyx,csyx->cs',st_,Pm,optimize=True)/np.sqrt(np.maximum((st_**2).sum((1,2))[:,None]*(Pm**2).sum((2,3)),1e-20)); js=cs.argmax(1); cc=cs[np.arange(n),js]; sd=np.array(SDV)[js]; P=PS[:,js]; q_=oi/S2; u=R0/S2*oi; am=(u*P*q_).sum((2,3))/np.maximum(((P*q_)**2).sum((2,3)),1e-20); mod=am[:,:,None,None]*P*q_; kv=wy>0
                def h(a):
                    with np.errstate(all='ignore'): return np.nanmedian(np.where(kv,a[...,2:9,2:9].mean((2,3)),nan),0)
                pk2=(.03*np.abs(mod).max((2,3)))[:,:,None,None]**2; hi=h((u-mod)**2/(1+(.15*mod)**2+pk2)); hi0=h(u**2); Su=np.abs((fy*wy**2).sum(0))/np.sqrt(np.maximum((wy**2).sum(0),1e-20)); flg=((s.Fl[np.asarray(I)[:,None,None,None],Yg[None,:,4:7],Xg[None,:,:,4:7]]/16.).mean((2,3))*kv).sum(0)/np.maximum(kv.sum(0),1)
                for e_ in L:
                    for jj in np.flatnonzero(np.hypot(y-e_['y'],x-e_['x'])<2.6): e_.setdefault('pr',[]).append((se,int(zn[jj]),int(y[jj]),int(x[jj]),[round(float(v_[jj]),2) for v_ in (S,cn,mn,cc,hi,hi0,sd[:,0],sd[:,1],flg,nk,z3)]))
                jj=np.flatnonzero((cc>.45)&(hi<2.6+.1*np.maximum(S-12,0)+.02*np.maximum(Su-100,0))&(flg<.5))  # yarkie sobytiya: forma zvezdy izvestna huzhe shuma
                if not len(jj): continue
                y,x=y[jj],x[jj]; fa,wa=s.lokalno(np.arange(N),y,x); on=np.zeros((N,len(jj)),bool); on[I]=okn[:,jj]; vn=(~on)&(wa>0); B0=np.maximum((wa**2*vn).sum(0),1e-20); fo=(fa*wa**2*vn).sum(0)/B0; Fa=(fa*wa**2*on).sum(0)/np.maximum((wa**2*on).sum(0),1e-20); LF.append(fa.T.astype(np.float16)); LE.append(np.clip(wa,0,6e4).T.astype(np.float16)); ma=np.array([s.Tr[max(0,a_-2):a_+3,max(0,b_-2):b_+3].max() for a_,b_ in zip(y,x)])
                C=dict(y=y,x=x,S=S[jj],Su=Su[jj],cn=cn[jj],mn=mn[jj],ni=ni[jj],nd=nd[jj],z3=z3[jj],cc=cc[jj],hi=hi[jj],hi0=hi0[jj],dy=sd[jj,0],dx=sd[jj,1],fl=flg[jj],n=nk[jj],F=Fa,Ft=Ft[jj],fo=fo,so=1/np.sqrt(B0),T=s.Tp[y,x],Ty=s.Ty[y,x],p=Wp[kw[jj]],q=Wq[kw[jj]]); C={a_:np.asarray(b_,np.float32) for a_,b_ in C.items()}; C['a']=np.full(len(jj),se); C['zn']=zn[jj].astype(int); C['t0']=np.array([tt[ep>=a_].min() for a_ in C['p']]); C['t1']=np.array([tt[ep<a_].max() for a_ in C['q']]); C['Tb']=s.T[:,y,x].T; C['pik']=s.Tr[y,x]/np.maximum(ma,1e-3); vi=np.full(len(jj),-1)
                for k,e_ in enumerate(L):
                    d_=np.hypot(y-e_['y'],x-e_['x'])<2.6
                    if not d_.any(): continue
                    zs=1 if e_.get('am',1.)>0 else -1; zz=C['zn']; ok=(zz>0)&(se>=e_['i']) if e_['v'] in ('sn','fl') else ((zz==zs)&(se==e_['i']) if e_['kl']=='sezon' else zz==(zs if se>=e_['i'] else -zs)); vi[d_]=np.where(ok[d_],k,-2)
                C['vl']=vi; VS.append(C)
        V={k:np.concatenate([c[k] for c in VS]) for k in VS[0]} if VS else {}
        if VS: V['ra'],V['de']=nebo(s.kad,V['y'].astype(float),V['x'].astype(float),s.g)
        return V,(np.concatenate(LF) if LF else np.zeros((0,N),np.float16)),(np.concatenate(LE) if LE else np.zeros((0,N),np.float16))
    def ocenit_noch(s,L=()):
        """vspyshki odnoj nochi: dva i bolee kadra podryad, forma tochki, chto tam bylo v ostal'noe vremya"""
        VS=[]; N=s.N; al=np.arange(N)
        for J,nv,y,x,S,mz in s.noch:
            I=np.array(J); R,Sg,oi,Yg,Xg=s.shtamp(I,y,x,5); f,w=s.lokalno(I,y,x,R,Sg,oi); PS=np.stack([setka(s.see[i]) for i in I]); R0=np.where(oi,R,0.).astype(np.float64); S2=Sg.astype(np.float64); v=oi/S2**2; sv=np.maximum(v.sum(0),1e-20); st=(R0*v).sum(0)/sv; wf=w**2; n=len(y); Pm=np.einsum('ic,isyx->csyx',wf/np.maximum(wf.sum(0),1e-20),PS,optimize=True); st_=st-np.median(st.reshape(n,-1),1)[:,None,None]; cs=np.einsum('cyx,csyx->cs',st_,Pm,optimize=True)/np.sqrt(np.maximum((st_**2).sum((1,2))[:,None]*(Pm**2).sum((2,3)),1e-20)); js=cs.argmax(1); cc=cs[np.arange(n),js]; kp=cc>.5
            if not kp.any(): continue
            q=np.flatnonzero(kp); y,x,S,mz,cc,js=y[q],x[q],S[q],mz[q],cc[q],js[q]; n=len(q); f,w=f[:,q],w[:,q]; R0,S2,oi,st=R0[:,q],S2[:,q],oi[:,q],st[q]; Yg,Xg=Yg[q],Xg[q]; sd=np.array(SDV)[js]; P=PS[:,js]; q_=oi/S2; u=R0/S2*oi; am=(u*P*q_).sum((2,3))/np.maximum(((P*q_)**2).sum((2,3)),1e-20); mod=am[:,:,None,None]*P*q_; kv=w>0
            def h(a):
                with np.errstate(all='ignore'): return np.nan_to_num(np.nanmax(np.where(kv,a[...,2:9,2:9].mean((2,3)),np.nan),0),nan=99.)
            pk2=(.03*np.abs(mod).max((2,3)))[:,:,None,None]**2; hi=h((u-mod)**2/(1+(.15*mod)**2+pk2)); hi0=h(u**2); flg=((s.Fl[I[:,None,None,None],Yg[None,:,4:7],Xg[None,:,:,4:7]]/16.).mean((2,3))*kv).sum(0)/np.maximum(kv.sum(0),1); j=np.flatnonzero((hi<4)&(flg<.5))
            if not len(j): continue
            y,x=y[j],x[j]; fa,wa=s.lokalno(al,y,x); vn=np.ones(N,bool); vn[I]=False; blz=np.abs(s.t-s.t[I].mean())<15; W2=wa**2
            def sr(m): B=(W2*m[:,None]).sum(0); return (fa*W2*m[:,None]).sum(0)/np.maximum(B,1e-20),1/np.sqrt(np.maximum(B,1e-20))
            F,sF=sr(~vn); fo,so=sr(vn&~blz); fb,sb=sr(vn&blz); gI=np.unique(s.gn[I]); fg,sg=sr(vn&np.isin(s.gn,gI)); fc,sc=sr(vn&np.isin(s.b,s.b[I])); p4=np.full((len(j),6),np.nan,np.float32); e4=p4.copy(); m4=min(6,len(I)); p4[:,:m4]=f[:m4,j].T; e4[:,:m4]=w[:m4,j].T; fr=np.full((len(j),6),-1,np.int16); fr[:,:m4]=I[:m4]; zo=np.where(vn[:,None],fa*wa,0.); C=dict(y=y,x=x,S=S[j],mz=mz[j],cc=cc[j],hi=hi[j],hi0=hi0[j],dy=sd[j,0],dx=sd[j,1],fl=flg[j],n=np.full(len(j),len(I)),nv=np.full(len(j),nv),F=F,sF=sF,fo=fo,so=so,fb=fb,sb=sb,fg=fg,sg=sg,fc=fc,sc=sc,zmx=zo.max(0),zmn=zo.min(0),T=s.Tp[y,x],Ty=s.Ty[y,x],ng=np.full(len(j),len(gI))); C={a_:np.asarray(b_,np.float32) for a_,b_ in C.items()}; C['t']=np.full(len(j),s.t[I].min()); C['p']=p4; C['e']=e4; C['fr']=fr; C['Tb']=s.T[:,y,x].T; C['st']=st[j].astype(np.float16); vi=np.full(len(j),-1)
            for k,e_ in enumerate(L): vi[np.hypot(y-e_['y'],x-e_['x'])<2.6]=k
            C['vl']=vi; VS.append(C)
        V={k:np.concatenate([c[k] for c in VS]) for k in VS[0]} if VS else {}
        if VS: V['ra'],V['de']=nebo(s.kad,V['y'].astype(float),V['x'].astype(float),s.g)
        return V
def vlozhit(s,rng,nsn=70,nzv=50,nfl=25):
    """podsadki: vspyshki i zvezdy, menyayushchie blesk. posle pervoj stopki, v kalibrovannyh edinicah"""
    H,W,N=s.H,s.W,s.N; D={i:[] for i in range(N)}; L=[]; t=s.t; sz=s.sez; gn=s.gn; m=s.med; s0=np.array([1/np.sqrt(np.median(s.S0[c][s.S0[c]>0])) if s.nb[c] and (s.S0[c]>0).any() else 1e9 for c in range(5)]); sn=(m/s0[:,None,None]).max(0); pk_=sn==maximum_filter(sn,5); br=np.argwhere(pk_&(sn>300)); ist=np.argwhere(pk_&(sn>8)&(sn<200)); zv=np.argwhere(pk_&(sn>30)&(sn<1500)); SZ=[a for a in range(sz.max()+1) if (sz==a).sum()>=5 and len(set(gn[sz==a]))>=2]
    if not SZ: return L
    def svob(y,x): return 25<y<H-25 and 25<x<W-25 and all((y-e['y'])**2+(x-e['x'])**2>22**2 for e in L)
    def dob(i,y,x,f):
        a,b=int(round(y)),int(round(x)); q=moffat1(s.see[i],x-b,y-a,13); q=f*q/q.sum(); q=q+rng.normal(0,1,q.shape)*np.sqrt(np.abs(q)*s.gk[i]); Z=s.Y[i,a-6:a+7,b-6:b+7]; ok=Z>BADT; Z[ok]+=q[ok].astype(np.float32); D[i].append((a,b,float(f)))
    for j in range(nsn):
        kl=('lyuboe','lyuboe','u_istochnika','u_yarkoj')[j%4]
        for _ in range(60):
            if kl=='lyuboe' or (kl=='u_yarkoj' and not len(br)) or (kl=='u_istochnika' and not len(ist)): y,x=rng.uniform(26,H-26),rng.uniform(26,W-26)
            elif kl=='u_yarkoj': q=br[rng.integers(len(br))]; r,a=rng.uniform(4,12),rng.uniform(0,6.283); y,x=q[0]+r*np.sin(a),q[1]+r*np.cos(a)
            else: q=ist[rng.integers(len(ist))]; r,a=abs(rng.normal(0,1.5)),rng.uniform(0,6.283); y,x=q[0]+r*np.sin(a),q[1]+r*np.cos(a)
            if svob(y,x): break
        else: continue
        a=int(SZ[rng.integers(len(SZ))]); I=np.flatnonzero(sz==a); t0=rng.uniform(t[I].min()-10,t[I].max()-5); up=rng.uniform(8,25); dn=rng.uniform(20,120); mg=rng.uniform(18.5,23.2); cv=rng.normal(.15,.3)
        for i in range(N):
            d=t[i]-t0; f=np.exp(-(d/up)**2) if d<0 else np.exp(-d/dn)
            if f>=.02: dob(i,y,x,10**(.4*(23.9-mg))*f*10**(.4*cv*(s.b[i]-2)))
        L.append(dict(v='sn',kl=kl,y=y,x=x,i=a,mag=mg))
    p0=moffat1(1.25*4/s.g,0,0,13); p0=p0.max()/p0.sum()
    for j in range(nzv):
        if not len(zv): break
        for _ in range(60):
            q=zv[rng.integers(len(zv))]; y,x=q[0]+rng.normal(0,.15),q[1]+rng.normal(0,.15)
            if svob(y,x): break
        else: continue
        a=int(SZ[rng.integers(len(SZ))]); nav=rng.random()<.4; I=np.flatnonzero(sz>=a if nav else sz==a); am=float(rng.choice([-1,-1,-.6,-.4,.4,.7,1.5])); pk=np.maximum(m[:,q[0],q[1]],0)/p0
        for i in I: dob(int(i),y,x,am*pk[s.b[i]])
        L.append(dict(v='zv',kl='navsegda' if nav else 'sezon',y=y,x=x,i=a,mag=float(23.9-2.5*np.log10(max(pk.max(),.01))),am=am))
    o=np.argsort(t); nochi=[]; k=[int(o[0])]
    for a,b in zip(o[:-1],o[1:]):
        if t[b]-t[k[0]]<.6: k.append(int(b))
        else: nochi.append(k); k=[int(b)]
    nochi=[k for k in nochi+[k] if len(k)>1]
    for j in range(nfl if nochi else 0):
        for _ in range(60):
            y,x=rng.uniform(26,H-26),rng.uniform(26,W-26)
            if svob(y,x): break
        else: continue
        k=nochi[rng.integers(len(nochi))]; mg=rng.uniform(17.5,21.8)
        for i in k: dob(i,y,x,10**(.4*(23.9-mg)))
        L.append(dict(v='fl',kl='noch',y=y,x=x,i=int(sz[k[0]]),mag=mg,k=k))
    s.Dv=D; return L
def obrabot(y,vyh,g=4,vlozh=True,pot=8,K=12,U=None,tiho=True):
    T=[time.time()]; s=Kusok(y,g,pot,U); T.append(time.time()); s.stopki(); s.kalib(); s.stopki(); T.append(time.time()); L=[]; nm=f"{y['c']}_{y['s']:03d}.npz"
    if vlozh: L=vlozhit(s,np.random.default_rng(sum(map(ord,nm)))); s.stopki()
    T.append(time.time()); s.razlozhit(K); T.append(time.time()); out=s.poisk(); T.append(time.time()); V,LF,LE=s.ocenit(out,L); V1=s.ocenit_noch(L); mj,my,mx=mesta(s.kad,s.H,s.W,g); M_=dict(M_j=mj,M_y=my,M_x=mx)
    if len(mj): yi,xi=np.round(my).astype(int),np.round(mx).astype(int); f,w=s.lokalno(np.arange(s.N),yi,xi); M_.update(M_f=f.T.astype(np.float16),M_w=w.T.astype(np.float16),M_T=s.Tp[yi,xi])
    if L: # ideal'naya sila podsadok
        f,w=s.lokalno(np.arange(s.N),np.array([int(round(e['y'])) for e in L]),np.array([int(round(e['x'])) for e in L]))
        for k,e in enumerate(L):
            a,b=int(round(e['y'])),int(round(e['x'])); ist=np.array([sum(q[2] for q in s.Dv[i] if q[0]==a and q[1]==b) for i in range(s.N)])
            for se in range(s.sez.max()+1):
                if not (e['i']==se or (e['v']=='zv' and e['kl']=='navsegda' and se>=e['i'])): continue
                I=s.sez==se if e['v']!='fl' else np.isin(np.arange(s.N),e['k']); z=ist[I]*w[I,k]; po={}; [po.__setitem__(int(q),po.get(int(q),0)+v**2) for q,v in zip(s.gn[I],z)]; e.setdefault('dg',[]).append((se,round(float(np.sqrt((z**2).sum())),1),int((np.abs(z)>3).sum()),sum(v>20 for v in po.values()),len(set(s.gn[I].tolist()))))
    nash=set(int(v) for v in V.get('vl',[]) if v>=0)|set(int(v) for v in V1.get('vl',[]) if v>=0 and L[int(v)]['v']=='fl'); Lo=[dict(v=e['v'],kl=e['kl'],mag=round(e['mag'],2),am=e.get('am',1.),i=e['i'],y=round(e['y'],1),x=round(e['x'],1),nash=j in nash,dg=e.get('dg'),pr=e.get('pr')) for j,e in enumerate(L)]; T.append(time.time())
    meta=dict(nm=nm,y=y,N=s.N,K=s.K,g=g,nc0=s.nc0,cpu=1,yark=round(s.dyark,3),osh=len([1 for o in s.osh if o[1]!='pusto']),osh_=[o for o in s.osh if o[1]!='pusto'][:20],gr=[round(float(q),3) for q in s.g_],nn=[(round(float(s.t[q[0]].min()),2),len(q[0]),q[1]) for q in s.noch],mb=round(s.mb),kad=[(round(k['mjd'],4),k['f'],int(g_),round(k['see'],2)) for k,g_ in zip(s.kad,s.gn)],im=[k['im'] for k in s.kad],kk=[float(k['k']*k.get('c',1.)) for k in s.kad],crval=s.kad[0]['crval'],crpix=s.kad[0]['crpix'],sez=[(round(float(s.t[s.sez==a].min()),1),round(float(s.t[s.sez==a].max()),1),int((s.sez==a).sum())) for a in range(s.sez.max()+1)],L=Lo,sek=[round(b-a,1) for a,b in zip(T[:-1],T[1:])])
    np.savez_compressed(vyh+'.ch.npz',meta=json.dumps(meta,default=float),LF=LF,LE=LE,**M_,**{'v_'+k:v for k,v in V.items()},**{'n_'+k:v for k,v in V1.items()}); os.replace(vyh+'.ch.npz',vyh); return meta,(len(V.get('y',[])),len(V1.get('y',[]))),s
def rabotnik(a):
    SP,pap,n0,n1,vl,pot,num,g=a; import random; t0=time.time(); k=0
    for i in range(n0,n1):
        y=SP[i]; v=f"{pap}/{y['c']}_{y['s']:03d}.npz"
        if os.path.exists(v): continue
        try: os.close(os.open(v+'.zanyato',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        try: m,n,s=obrabot(y,v,g=g,vlozh=bool(vl) and (sum(map(ord,y['c']))*7+y['s'])%vl==0,pot=pot); del s; k+=1; print(time.strftime('%H:%M:%S',time.gmtime()),num,m['nm'],'kadrov',m['N'],'osh',m['osh'],'yark',m['yark'],'pikov',m['nc0'],'kand',n,'sek',m['sek'],round(sum(m['sek'])),flush=True)
        except Exception as e:
            import traceback; np.savez(v,osh=repr(e)[:200]); print('OSHIBKA',y,repr(e)[:200],traceback.format_exc()[-300:].replace('\n',' | '),flush=True)
def main():
    import multiprocessing as mp
    SP=json.load(open(sys.argv[1])); pap=sys.argv[2]; n0,n1,np_=map(int,sys.argv[3:6]); vl=int(sys.argv[6]) if len(sys.argv)>6 else 1; pot=int(sys.argv[7]) if len(sys.argv)>7 else 8; g=int(sys.argv[8]) if len(sys.argv)>8 else 4; os.makedirs(pap,exist_ok=True)
    P=[mp.get_context('fork').Process(target=rabotnik,args=((SP,pap,n0,min(n1,len(SP)),vl,pot,i,g),)) for i in range(np_)]
    for q in P: q.start(); time.sleep(3)
    for q in P: q.join()
    print('KONEC',flush=True)
if __name__=='__main__': main()
