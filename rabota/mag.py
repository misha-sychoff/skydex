# N325 mag.py <spisok.json> <vyhod> <processov> : odin kusok 2,93 MGc iz zapisi 0000 (2,8 Gc) po HTTP Range, okna vokrug vydelennyh chastot v raznyh sistemah
import sys,os,json,time,re,struct,io,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import tritij as T; from tritij import rng,uzel,HF,dlina
import h5py,hdf5plugin
def najti(u,b,F):
    """kuski (po vremeni) s chastotoj F: [(t,adres,razmer,maska)], shapka"""
    n=dlina(u); f=h5py.File(HF(u,b,n),'r'); d=f['data']; a=d.attrs; fch,fo,ts,t0=[float(a[k]) for k in('fch1','foff','tsamp','tstart')]; ct,_,cf=d.chunks; sh=d.shape; O=[]; j=int((F-fch)/fo)//cf*cf; f.close()
    K=[m.start() for m in re.finditer(b'TREE\x01',b)]; k=max(K,key=lambda i:b[i+5]); need=[(t,0,j) for t in range(0,sh[0],ct)]; lv,E=uzel(b[k:k+3136],3)
    while lv>0:
        ks=[e[2] for e in E]; ad=sorted({E[max(0,np.searchsorted([x[0]*1e12+x[2] for x in ks],q[0]*1e12+q[2],side='right')-1)][3] for q in need}); q=rng(u,[(a_,3136) for a_ in ad]); E=[]
        for a_ in ad: lv,e=uzel(q[a_],3); E+=e
        E.sort(key=lambda e:(e[2][0],e[2][2]))
    s=set(need); return [(e[2][0],e[3],e[0],e[1]) for e in E if e[2] in s],dict(fch=fch+fo*j,fo=fo,ts=ts,t0=t0,T=sh[0],cf=cf,ct=ct)
def kusok(u,F):
    b=rng(u,[(0,65536)])[0]; W,h=najti(u,b,F)
    if not W: return None,h
    X=np.zeros((h['T'],h['cf']),np.float32)
    for g in range(0,len(W),4):
        q=rng(u,[(a,n) for _,a,n,_ in W[g:g+4]])
        for t,a,n,fm in W[g:g+4]: X[t:t+h['ct']]=T.raspak({0:(fm,q[a])},h['ct'],h['cf'],h['ct'])[:h['T']-t]
    return X,h
def skor(ra,dec,mjd,loc):
    """(v barycentr, lsr, gal, cmb) km/s: popravka luchevoj skorosti, f_sistemy = f_tel*(1+v/c)"""
    from astropy.time import Time; from astropy.coordinates import SkyCoord; import astropy.units as u
    sc=SkyCoord(ra*u.deg,dec*u.deg); vb=sc.radial_velocity_correction('barycentric',obstime=Time(mjd,format='mjd'),location=loc).to(u.km/u.s).value; g=sc.galactic; l,b=g.l.rad,g.b.rad; n=np.array([np.cos(b)*np.cos(l),np.cos(b)*np.sin(l),np.sin(b)]); l0,b0=np.radians(264.021),np.radians(48.253)
    return dict(bar=vb,lsr=vb+np.array([11.1,12.24,7.25])@n,gal=vb+np.array([11.1,245.24,7.25])@n,cmb=vb+369.82*np.array([np.cos(b0)*np.cos(l0),np.cos(b0)*np.sin(l0),np.sin(b0)])@n)
C=299792.458; FR={'mu':4463.302,'pi':4462.336}; OK_={'bar':300.,'cmb':3000.,'lsr':20000.,'gal':20000.}
def sdvig_sum(Y,k0,dr,hw):
    """slozhit' stroki s tochnym uhodom dr (kanalov na stroku) vokrug kanala k0 (drobnyj), okno +-hw kanalov"""
    O=np.zeros(2*hw+1); 
    for t in range(Y.shape[0]): a=int(round(k0+dr*t))-hw; O+=Y[t,a:a+2*hw+1]
    return O
def odin(z):
    try:
        from astropy.coordinates import EarthLocation; loc=EarthLocation.from_geodetic(-79.8398,38.4331,824.); X,h=kusok(z['u'],4462.8)
        if X is None: return dict(id=z['id'],er='net kuska')
        cf=h['cf']; fo=h['fo']*1e6; md=np.median(X[:,::16],1)[:,None]; X/=md; B=np.median(X.reshape(X.shape[0],-1,1024),2).repeat(1024,1) if False else None
        # vyrovnyat' formu polosy: mediana po 4096 kanalam
        P=X.mean(0).reshape(-1,4096); P=np.median(P,1); P=np.interp(np.arange(cf),np.arange(len(P))*4096+2048,P); X/=P[None]; X-=1; sg=1.4826*np.median(np.abs(X[:,::7]-np.median(X[:,::7]))); R=[]
        mj=h['t0']; v0=skor(z['ra'],z['dec'],mj,loc); v1=skor(z['ra'],z['dec'],mj+h['ts']*h['T']/86400.,loc); rs=np.random.default_rng(7)
        for nm,F in list(FR.items())+[('k%d'%i,float(f)) for i,f in enumerate(h['fch']+h['fo']*rs.uniform(.15,.85,75)*cf)]:
            for s in OK_:
                fa,fb=[F/(1+v[s]/C) for v in (v0,v1)]; k0=(fa-h['fch'])/h['fo']; k1=(fb-h['fch'])/h['fo']; hw=int(OK_[s]/abs(fo))
                if nm[0]=='k' and s in('lsr','gal'): continue
                if not hw+80<min(k0,k1)<=max(k0,k1)<cf-hw-80: continue
                S=sdvig_sum(X,k0,(k1-k0)/h['T'],hw+40); c=np.r_[0,np.cumsum(S)]; best=(-9,)
                for w in (1,4,16,64):
                    q=(c[w:]-c[:-w]); q=q-np.median(q); s_=1.4826*np.median(np.abs(q))+1e-9; i=int(q.argmax()); best=max(best,(round(float(q[i]/s_),1),w,round(float((i+w/2-(hw+40.5))*fo),1)))
                R.append((nm,s)+best)
        return dict(id=z['id'],cel=z['cel'],mjd=mj,sg=float(sg),T=h['T'],R=[r for r in R if r[0][0]!='k' or r[2]>6],nk=sum(r[0][0]=='k' for r in R),mk=max([r[2] for r in R if r[0][0]=='k'],default=None))
    except Exception as e: return dict(id=z['id'],er=repr(e)[:200])
if __name__=='__main__':
    from multiprocessing import get_context
    L=json.load(open(sys.argv[1])); o=open(sys.argv[2],'a'); got={json.loads(l)['id'] for l in open(sys.argv[2])}; L=[z for z in L if z['id'] not in got]; t0=time.time(); print('fajlov',len(L),flush=True)
    with get_context('spawn').Pool(int(sys.argv[3]),maxtasksperchild=20) as p:
        for k,r in enumerate(p.imap_unordered(odin,L)):
            o.write(json.dumps(r)+'\n'); o.flush()
            if k%20==0: print(time.strftime('%H:%M:%S'),k+1,len(L),str(r)[:150],'ost min',round((time.time()-t0)/60/(k+1)*(len(L)-k-1)),flush=True)
    print('KONEC',flush=True)
