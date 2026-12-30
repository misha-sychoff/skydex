# N296 "Hor": slozhenie srednih spektrov vseh zvyozd v raznyh sistemah otschyota. python3 hor296.py <vyhod.npz> <perestanovok> <processov>
import sys,os,glob,json,time,numpy as np; from multiprocessing import get_context
FO=-750/262144.; NF=1024; F0=1000.; NG=int(1850/abs(FO)); C=299792.458; SIS=('pribor','bari','zvezda','lsr','gal','cmb'); W=[1,2,4,8,16,32]
def mad_lok(v,p=1024):
    n=len(v)//p; B=v[:n*p].reshape(n,p); m=np.nanmedian(B,1); s=1.4826*np.nanmedian(np.abs(B-m[:,None]),1); s=np.median(np.stack([np.r_[s[:1],s[:-1]],s,np.r_[s[1:],s[-1:]]]),0); return np.r_[np.repeat(s,p),np.full(len(v)-n*p,s[-1])]
def beg_med(d,k=129,b=16):
    n=len(d)//b; y=np.nanmedian(d[:n*b].reshape(n,b),1); h=k//2; Y=np.pad(y,h,mode='edge'); m=np.median(np.lib.stride_tricks.sliding_window_view(Y,k),1); return np.interp(np.arange(len(d)),np.arange(n)*b+b/2,m)
def podg(a):
    p,fch=a
    try:
        E=np.load(p).astype(np.float32); d=E[[0,2,4]].mean(0)-E[[1,3,5]].mean(0); d=d-beg_med(d); s=np.maximum(mad_lok(d),2e-4); k=np.arange(len(d))%NF; m=(k>=31)&(k<NF-31)&~((k>=508)&(k<516))&np.isfinite(d); d[~m]=0; return p,fch,d.astype(np.float32),np.where(m,1/s**2,0).astype(np.float32)
    except Exception as e: return p,fch,None,None
def init(z,mk): global Z,MK; Z,MK=z,mk
def slozh(a):
    # a: spisok (zvezda, [(indeks, dop. mnozhitel' chastoty)])
    imya,GR=a; N_=np.zeros(NG); D_=np.zeros(NG); PO=[np.zeros((2,NG)) for _ in range(2)]
    for q,(zv,L) in enumerate(GR):
        n=np.zeros(NG); d=np.zeros(NG)
        for j,mn in L:
            fch,x,w=Z[j]; f=(fch+FO*np.arange(len(x)))*mn; i=np.rint((f-F0)/abs(FO)).astype(np.int64); ok=(i>=0)&(i<NG)&(w>0); i=i[ok]; ww=w[ok]; n+=np.bincount(i,x[ok]*ww,NG); d+=np.bincount(i,ww,NG)
        z=np.clip(n/np.sqrt(np.maximum(d,1e-9)),-4,4)*np.sqrt(d); N_+=z; D_+=d; h=q%2; PO[h][0]+=z; PO[h][1]+=d
    O=[]
    for w in W:
        c=np.r_[0,np.cumsum(N_)]; e=np.r_[0,np.cumsum(D_)]; st=max(1,w//2); i=np.arange(0,NG-w,st); a_=c[i+w]-c[i]; b_=e[i+w]-e[i]; ok=b_>.25*np.median(b_[b_>0]); z=np.where(ok,a_/np.sqrt(np.maximum(b_,1e-9)),0.); g=z[ok]; s=1.4826*np.median(abs(g-np.median(g))); z=np.where(ok,(z-np.median(g))/s,0.)
        hz=[]
        for h in (0,1): c1=np.r_[0,np.cumsum(PO[h][0])]; e1=np.r_[0,np.cumsum(PO[h][1])]; hz.append((c1[i+w]-c1[i])/np.sqrt(np.maximum(e1[i+w]-e1[i],1e-9))/s)
        for zn in (1,-1):
            t=np.argsort(-zn*z)[:12]
            for k in t: O.append((w,zn,round(F0+abs(FO)*(i[k]+w/2),4),round(float(z[k]),2),round(float(hz[0][k]),2),round(float(hz[1][k]),2),round(float(a_[k]/max(b_[k],1e-9)),7)))
    return imya,O,(N_.astype(np.float32),D_.astype(np.float32)) if not imya.startswith('p') else None
if __name__=='__main__':
    from astropy.time import Time; from astropy.coordinates import SkyCoord,EarthLocation; import astropy.units as u
    vy,NP,P=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); M=json.load(open('/content/bl/hor_meta.json')); J={}
    for v in ('v0','v1','v2','v3'):
        if os.path.exists(f'/content/bl/{v}.jsonl'):
            for l in open(f'/content/bl/{v}.jsonl'):
                j=json.loads(l)
                if 'ev' in j: J.setdefault(j['id'],(f'/content/bl/{v}_sp/%08d.npy'%j['id'],j['fch1']))
    A=[x for i,x in J.items() if os.path.exists(x[0])]; ids=[i for i,x in J.items() if os.path.exists(x[0])]; t0=time.time(); loc=EarthLocation.from_geodetic(-79.8398,38.4331,824.)
    with get_context('fork').Pool(P) as p: R=p.map(podg,A,chunksize=4)
    ok=[k for k,r in enumerate(R) if r[2] is not None and r[1]>1500]; ids=[ids[k] for k in ok]; Z=[(R[k][1],R[k][2],R[k][3]) for k in ok]; del R; print('seansov',len(Z),'sek',round(time.time()-t0),flush=True)
    # maska pomeh po pribornoj chastote
    G6=np.zeros(NG); GN=np.zeros(NG)
    for fch,x,w in Z: i=np.rint((fch+FO*np.arange(len(x))-F0)/abs(FO)).astype(np.int64); q=(i>=0)&(i<NG)&(w>0); G6+=np.bincount(i[q],(abs(x[q])*np.sqrt(w[q])>6).astype(float),NG); GN+=np.bincount(i[q],minlength=NG)
    pl=(G6>.03*GN)&(G6>=3); pl=np.convolve(pl,np.ones(5),'same')>0; print('kanalov s pomehami',int(pl.sum()),'iz',int((GN>0).sum()),flush=True)
    for fch,x,w in Z: i=np.rint((fch+FO*np.arange(len(x))-F0)/abs(FO)).astype(np.int64).clip(0,NG-1); w[pl[i]]=0
    # vtoraya maska: chto stoit na meste po nashemu priboru (shag 2: |Z|>5 v pribornoj sisteme na lyuboj shirine)
    D0={}; [D0.setdefault(M[str(i)]['main'],[]).append((k,1.)) for k,i in enumerate(ids)]; Lz=list(D0.items()); init(Z,None)
    N_=np.zeros(NG); D_=np.zeros(NG)
    for q,(zv_,L_) in enumerate(Lz):
        n=np.zeros(NG); d=np.zeros(NG)
        for j,mn in L_: fch,x,w=Z[j]; i=np.rint((fch+FO*np.arange(len(x))-F0)/abs(FO)).astype(np.int64); ok_=(i>=0)&(i<NG)&(w>0); i=i[ok_]; ww=w[ok_]; n+=np.bincount(i,x[ok_]*ww,NG); d+=np.bincount(i,ww,NG)
        z=np.clip(n/np.sqrt(np.maximum(d,1e-9)),-4,4)*np.sqrt(d); N_+=z; D_+=d
    p2=np.zeros(NG,bool)
    for w in W:
        c=np.r_[0,np.cumsum(N_)]; e=np.r_[0,np.cumsum(D_)]; i=np.arange(0,NG-w); a_=c[i+w]-c[i]; b_=e[i+w]-e[i]; ok_=b_>.25*np.median(b_[b_>0]); z=np.where(ok_,a_/np.sqrt(np.maximum(b_,1e-9)),0.); g=z[ok_]; s=1.4826*np.median(abs(g-np.median(g))); z=np.where(ok_,(z-np.median(g))/s,0.); h=np.where(abs(z)>5)[0]
        for k in h: p2[k:k+w]=True
    fg=F0+abs(FO)*np.arange(NG); isk=((fg>1415)&(fg<1426))|((fg>1610)&(fg<1614))|((fg>1664)&(fg<1669))|((fg>1719)&(fg<1722)); p2=(np.convolve(p2,np.ones(9),'same')>0)&~isk; print('vtoraya maska',int(p2.sum()),'polosy MGc',np.unique(np.round(fg[p2])).tolist()[:80],flush=True); np.save(vy+'_maska2.npy',np.packbits(p2|(pl>0)))
    for fch,x,w in Z: i=np.rint((fch+FO*np.arange(len(x))-F0)/abs(FO)).astype(np.int64).clip(0,NG-1); w[p2[i]]=0
    ME=[M[str(i)] for i in ids]; sc=SkyCoord([m['ra'] for m in ME]*u.deg,[m['dec'] for m in ME]*u.deg); vb=sc.radial_velocity_correction('barycentric',obstime=Time([m['mjd'] for m in ME],format='mjd'),location=loc).to(u.km/u.s).value; g=sc.galactic; l,b=g.l.rad,g.b.rad; n=np.stack([np.cos(b)*np.cos(l),np.cos(b)*np.sin(l),np.sin(b)]); lsr=np.array([11.1,12.24,7.25])@n; gal=np.array([11.1,12.24+233.,7.25])@n; l0,b0=np.radians(264.021),np.radians(48.253); cmb=369.82*np.array([np.cos(b0)*np.cos(l0),np.cos(b0)*np.sin(l0),np.sin(b0)])@n; rv=np.array([m['rv'] if m['rv'] is not None and abs(m['rv'])<600 else np.nan for m in ME])
    V=dict(pribor=0*vb,bari=vb,zvezda=vb-rv,lsr=vb+lsr,gal=vb+gal,cmb=vb+cmb); zv=[m['main'] for m in ME]; rng=np.random.default_rng(5)
    def gruppy(v,per=None):
        D={}
        for k in range(len(Z)):
            x=v[k]
            if not np.isfinite(x): continue
            D.setdefault(zv[k],[]).append((k,1/(1+x/C)))
        L=list(D.items()); r=np.random.default_rng(3); r.shuffle(L); return L
    Zd=[(s,gruppy(V[s])) for s in SIS]; pol=np.array([z[0]>2500 for z in Z])
    for q in range(NP):
        for s in ('bari','zvezda','cmb'):
            v=V[s].copy(); 
            for t in (True,False): k=np.where((pol==t)&np.isfinite(v))[0]; v[k]=v[rng.permutation(k)]
            Zd.append((f'p{q}_{s}',gruppy(v)))
    print('zadach',len(Zd),'zvyozd',len(set(zv)),'s luchevoj skorost\'yu',int(np.isfinite(rv).sum()),flush=True); RR={}; SU={}
    with get_context('fork').Pool(P) as p:
        for i,(im,O,su) in enumerate(p.imap_unordered(slozh,Zd)):
            RR[im]=O
            if su: SU[im]=su
            if i%20==0: print(i,round(time.time()-t0),flush=True)
    json.dump(dict(R=RR,ids=ids,n=len(Z)),open(vy+'.json','w')); np.savez_compressed(vy,**{k+'_n':v[0] for k,v in SU.items()},**{k+'_d':v[1] for k,v in SU.items()}); print('KONEC',round(time.time()-t0),flush=True)
