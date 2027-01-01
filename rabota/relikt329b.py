# N329: temperatura relikta vokrug galaktik po sloyam cz i kol'cam v Mpk; oshibka: povoroty kataloga po pryamomu voskhozhdeniyu (tochnyj sdvig stolbcov v proekcii CAR)
# karty ACT DR6.02+Planck f090,f150,f220 (shag 0.5'), ogrubleny v 4 raza (2')
import numpy as np,pandas as pd,sys,os,json,time; from numba import njit,prange; import scipy.fft as sf
sys.path.insert(0,'/content/act'); import holod as HD
G='/content/g329/'; K=4; NX,NY=HD.NX//K,HD.NY//K; H0=70.; BD=HD.BD
dec=lambda: (np.arange(NY)*K+(K-1)/2+1-7560.5)/120.; ra=lambda: (-((np.arange(NX)*K+(K-1)/2)+1-21601)/120.)%360
def karty():
    """T (mkK) na shage 2' i dolya zhivyh tochek"""
    f=G+'k.npz'
    if os.path.exists(f): z=np.load(f); return {b:z[b] for b in BD},z['ok']
    O={}; ok=np.ones((NY,NX),bool)
    for b in BD:
        m,v=HD.M(b+'_map'),HD.M(b+'_ivar'); S=np.zeros((NY,NX),np.float32)
        for j in range(NY):
            t=np.array(m[j*K:(j+1)*K],np.float32); w=np.array(v[j*K:(j+1)*K])>0; n=w.reshape(K,NX,K).sum((0,2)); S[j]=np.where(w,t,0).reshape(K,NX,K).sum((0,2))/np.maximum(n,1); ok[j]&=n==K*K
        O[b]=S
    np.savez(f,ok=ok,**O); return O,ok
@njit(parallel=True)
def krugi(msk,xr,yr,rr,dec_,cd_,NX,step):
    """vyrezat' krugi radiusa rr (grad) vokrug (stolbec xr, sklonenie yr)"""
    for g in prange(len(xr)):
        for j in range(len(dec_)):
            dy=dec_[j]-yr[g]
            if abs(dy)>rr[g]: continue
            h=int(np.sqrt(max(rr[g]**2-dy*dy,0.))/max(cd_[j],1e-3)/step)+1
            for i in range(int(xr[g])-h,int(xr[g])+h+1): msk[j,i%NX]=False
@njit
def risuj(W,xr,yr,r0,r1,dec_,NX,step):
    """kazhdaya galaktika: kol'co r0..r1 (grad), summa vesov 1"""
    d2r=np.pi/180; n=0
    for g in range(len(xr)):
        sy,cy=np.sin(yr[g]*d2r),np.cos(yr[g]*d2r); c0,c1=np.cos(r0[g]*d2r),np.cos(r1[g]*d2r); A=0.
        for pas in range(2):
            for j in range(len(dec_)):
                dy=dec_[j]-yr[g]
                if abs(dy)>r1[g]: continue
                sj,cj=np.sin(dec_[j]*d2r),np.cos(dec_[j]*d2r); q=(c1-sy*sj)/(cy*cj)
                if q>=1: continue
                dm=180. if q<=-1 else np.arccos(q)/d2r
                h=min(int(dm/step),NX//2-1)
                for i in range(-h,h+1):
                    x=int(np.round(xr[g]))+i; c=sy*sj+cy*cj*np.cos((x-xr[g])*step*d2r)
                    if c>=c1 and c<c0:
                        if pas==0: A+=cj
                        else: W[j,x%NX]+=cj/A
            if A==0: break
        if A>0: n+=1
    return n
def sglad(Q,msk,de,sig):
    """srednee po okruzhayushchim zhivym tochkam, gauss sigma (grad), s uchetom sklonenij"""
    from scipy.ndimage import gaussian_filter1d
    k=3; ny=NY//k; q=np.where(msk,Q,0)[:ny*k].reshape(ny,k,NX//k,k).sum((1,3)); m=msk[:ny*k].reshape(ny,k,NX//k,k).sum((1,3)).astype(float); d=de[:ny*k].reshape(ny,k).mean(1); st=k*K/120.; n=NX//k; fr=np.fft.rfftfreq(n)*2*np.pi
    def g(a): F=np.fft.rfft(a,axis=1)*np.exp(-.5*(fr[None]*(sig/st/np.cos(np.radians(d)))[:,None])**2); a=np.fft.irfft(F,n,axis=1); return gaussian_filter1d(a*np.cos(np.radians(d))[:,None],sig/st,axis=0,mode='constant')
    r=g(q)/np.maximum(g(m),1e-3); r=np.repeat(np.repeat(r,k,0),k,1); o=np.zeros_like(Q); o[:ny*k]=r; o[ny*k:]=r[-1:]; return o
def vesa():
    """vesa treh chastot: relikt 1, teplyj SZ 0, pyl' 0 (v mkK relikta)"""
    nu=np.array([HD.NU[b] for b in BD]); x=HD.h_*nu*1e9/HD.k_/HD.Tc; sz=x/np.tanh(x/2)-4; T,be=20.,1.6; I=nu**be*np.array([HD.Bt(n,T) for n in nu]); d=I/np.array([HD.dBdT(n) for n in nu]); d/=d[2]
    M=np.array([np.ones(3),sz,d]); w=np.linalg.solve(M,np.array([1.,0,0])); return w,sz,d
SL=((300,4500),(4500,9000),(9000,15000),(15000,24000)); KO=((.1,.3),(.3,1.),(1.,3.),(3.,10.))
if __name__=='__main__':
    t0=time.time(); T,ok=karty(); w,sz,du=vesa(); print('vesa relikta',w.round(2),'sz',sz.round(2),'pyl',du.round(3),'sek',round(time.time()-t0),flush=True); T=dict(T); T['chist']=sum(w[i]*T[b] for i,b in enumerate(BD)).astype(np.float32); de,rr=dec(),ra(); cd=np.cos(np.radians(de)); st=K/120.
    from astropy.coordinates import SkyCoord; import astropy.units as u
    X,Y=np.meshgrid(rr,de); gb=np.empty((NY,NX),np.float32)
    for j in range(0,NY,200): gb[j:j+200]=SkyCoord(X[j:j+200]*u.deg,Y[j:j+200]*u.deg).galactic.b.deg
    ok=ok&(np.abs(gb)>float(os.environ.get('BMIN','25')))&(de[:,None]<21.)&(de[:,None]>-61.5); P=pd.read_parquet(G+'yarkie.parquet'); xc=lambda a: ((21601-1-((np.asarray(a)+180)%360-180)*120.)-(K-1)/2)/K
    msk=ok.copy(); krugi(msk,xc(P.ra),P.de.values.astype(float),np.full(len(P),8/60.),de,cd,NX,st); print('ploshchad maski',round(float((msk*cd[:,None]).sum()*st*st)),'bez yarkih',round(float((ok*cd[:,None]).sum()*st*st)),'yarkih',len(P),'sek',round(time.time()-t0),flush=True)
    FM=sf.rfft(msk.astype(np.float32),axis=1,workers=6); FT={}; sr={}
    HP=float(os.environ.get('HP','0')); SV={}
    for b in T:
        m0=float((T[b]*msk*cd[:,None]).sum()/(msk*cd[:,None]).sum()); sr[b]=m0
        if HP>0: T[b]=(T[b]-m0-sglad((T[b]-m0).astype(np.float64),msk,de,HP)).astype(np.float32); m0=float((T[b]*msk*cd[:,None]).sum()/(msk*cd[:,None]).sum())
        FT[b]=sf.rfft(np.where(msk,T[b]-m0,0).astype(np.float32),axis=1,workers=6)
    print('srednie',{k:round(v,1) for k,v in sr.items()},'rms',{b:round(float(np.std(T[b][msk])),1) for b in T},flush=True); R=[]; VY=G+(sys.argv[1] if len(sys.argv)>1 else 'r0')
    C=pd.read_parquet(G+'kat.parquet')   # ra de cz tip kat
    for im,Q in C.groupby('vyb'):
        for (c0,c1) in SL:
            q=Q[(Q.cz>=c0)&(Q.cz<c1)]
            if len(q)<50: continue
            D=q.cz.values/H0
            for (a,b_) in KO:
                r0,r1=np.degrees(a/D),np.degrees(b_/D); k=(r1<15)&(r1>2.5/60)
                if k.sum()<50: continue
                W=np.zeros((NY,NX),np.float64); n=risuj(W,xc(q.ra.values[k]),q.de.values[k].astype(float),r0[k],r1[k],de,NX,st); FW=np.conj(sf.rfft(W,axis=1,workers=6)); N=sf.irfft((FW*FM).sum(0),NX); O={}
                for b in T:
                    c=sf.irfft((FW*FT[b]).sum(0),NX)/np.maximum(N,1e-9); far=np.ones(NX,bool); z=int(5/st); far[:z]=False; far[-z:]=False; far&=N>.5*N[0]; s=c[far]; SV[f'{im}|{c0}|{a}|{b}']=c.astype(np.float32); SV[f'{im}|{c0}|{a}|N']=N.astype(np.float32); O[b]=(float(c[0]),float(s.mean()),float(s.std()),float((s<=c[0]).mean()),int(far.sum()))
                R.append(dict(vyb=im,cz=(c0,c1),mpk=(a,b_),n=int(k.sum()),nef=float(N[0]),ug=float(np.median(r1[k])*60),O=O)); x=O['chist']; y=O['f150']
                print(im,c0,c1,'Mpk',a,b_,'gal',int(k.sum()),'vidno %.0f'%N[0],"ugol do %.0f'"%(np.median(r1[k])*60),'| 150: %.2f +- %.2f p %.4f'%(y[0]-y[1],y[2],y[3]),'| chist: %.2f +- %.2f p %.4f'%(x[0]-x[1],x[2],x[3]),'| 98: %.2f +- %.2f'%(O['f090'][0]-O['f090'][1],O['f090'][2]),'| 225: %.2f +- %.2f'%(O['f220'][0]-O['f220'][1],O['f220'][2]),round(time.time()-t0),'s',flush=True); json.dump(R,open(VY+'.json','w'))
    np.savez_compressed(VY+'_s.npz',**SV); print('KONEC',flush=True)
