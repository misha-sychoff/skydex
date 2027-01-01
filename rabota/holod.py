# N327 holod.py : ACT+Planck f090,f150,f220 (CAR 0.5') -> soglasovannyj fil'tr po polosam skloneniya -> piki oboih znakov, potoki vo vseh polosah
import numpy as np,sys,os,json,time,ast; from scipy.ndimage import maximum_filter,uniform_filter,zoom; from concurrent.futures import ThreadPoolExecutor
import scipy.fft as sf
D='/content/act/'; BD=('f090','f150','f220'); FW=dict(f090=2.06,f150=1.42,f220=1.02); NU=dict(f090=97.8,f150=149.6,f220=225.0); NX,NY=43200,10320; Tc=2.7255; h_,k_,c_=6.62607e-34,1.380649e-23,2.99792458e8; AM=np.pi/180/60
def dBdT(nu): x=h_*nu*1e9/k_/Tc; return 2*h_*(nu*1e9)**3/c_**2*x*np.exp(x)/(np.exp(x)-1)**2/Tc     # Vt/m2/Gc/sr/K
def Bt(nu,T): x=h_*nu*1e9/k_/T; return 2*h_*(nu*1e9)**3/c_**2/(np.exp(x)-1)
OM={b:np.pi/4/np.log(2)*(FW[b]*AM)**2*1.0 for b in BD}; JY={b:dBdT(NU[b])*OM[b]*1e-6*1e26*1e3 for b in BD}   # mYan na mkK v pike lucha
def M(n): return np.memmap(D+n+'_T.fits','>f4','r',shape=(NY,NX))
def dec(j): return (j+1-7560.5)/120.
def polosa(b,j0,j1,pad,inj=None):
    a0,a1=max(0,j0-pad),min(NY,j1+pad); t=np.array(M(b+'_map')[a0:a1],np.float32); iv=np.array(M(b+'_ivar')[a0:a1],np.float32); cd=np.cos(np.radians(dec((j0+j1)/2)))
    if inj is not None:
        for (y,x,s) in inj:
            yy,xx=np.mgrid[-12:13,-int(12/cd)-2:int(12/cd)+3]; r2=(yy*.5)**2+(xx*.5*cd)**2; g=np.exp(-4*np.log(2)*r2/FW[b]**2)*s/JY[b]; yi=y-a0
            if 12<=yi<len(t)-13: t[yi-12:yi+13,(x+xx[0])%NX]+=g
    ok=(iv>0)&np.isfinite(t); t=np.where(ok,t,0); w=np.sqrt(np.median(iv[ok])) if ok.any() else 1.
    # normirovka na shum, chtoby glubina nablyudenij ne meshala
    s=np.sqrt(np.maximum(uniform_filter(iv,(25,int(25/cd)|1)),1e-12)); q=t*np.minimum(s/w,3); n0,n1=sf.next_fast_len(len(t)),NX; F=sf.rfft2(q,(n0,n1),workers=4)
    ly=sf.fftfreq(n0,.5*AM)*2*np.pi; lx=sf.rfftfreq(n1,.5*AM*cd)*2*np.pi; l=np.sqrt(ly[:,None]**2+lx[None]**2); bi=np.minimum((l/60).astype(int),400); P=np.bincount(bi.ravel(),(np.abs(F)**2).ravel())/np.maximum(np.bincount(bi.ravel()),1); P=np.maximum(np.convolve(np.pad(P,2,mode='edge'),np.ones(5)/5,'valid'),1e-9*P.max())
    si=FW[b]*AM/2.3548; B=np.exp(-.5*(l*si)**2); W=B/P[bi]; W[l<300]=0; nr=(W*B).astype(np.float64); dup=np.ones(nr.shape[1]); dup[1:]=2; dup[-1]=1 if n1%2==0 else 2
    norm=(nr*dup).sum()/(n0*n1)*(.5*AM*.5*AM*cd)**-1*(.5*AM*.5*AM*cd); g=sf.irfft2(F*W,(n0,n1),workers=4)[:len(t)]; 
    # kalibrovka: otklik na tochku s pikom 1
    u=np.zeros((n0,n1),np.float32); yy,xx=np.mgrid[-15:16,-int(15/cd)-2:int(15/cd)+3]; u[n0//2-15:n0//2+16,n1//2+xx[0]]=np.exp(-4*np.log(2)*((yy*.5)**2+(xx*.5*cd)**2)/FW[b]**2); r=sf.irfft2(sf.rfft2(u,workers=4)*W,(n0,n1),workers=4); k=r[n0//2,n1//2]; g=g/k/np.maximum(np.minimum(s/w,3),1e-6)   # mkK v pike lucha
    # mestnyj shum: MAD v kletkah ~1 gradus
    cy,cx=max(1,len(t)//120),max(1,int(NX*cd//120)); hy,hx=len(t)//cy,NX//cx; z=g[:cy*hy,:cx*hx].reshape(cy,hy,cx,hx).transpose(0,2,1,3).reshape(cy,cx,-1); oz=ok[:cy*hy,:cx*hx].reshape(cy,hy,cx,hx).transpose(0,2,1,3).reshape(cy,cx,-1); z=np.where(oz,z,np.nan); sg=1.4826*np.nanmedian(np.abs(z-np.nanmedian(z,-1,keepdims=True)),-1); sg=np.where(oz.mean(-1)>.5,sg,np.nan); md=np.nanmedian(sg); S=zoom(np.nan_to_num(sg,nan=1e6),(len(t)/cy,NX/cx),order=1,mode='nearest',grid_mode=True)[:len(t),:NX]
    S=np.where(ok&(uniform_filter(ok.astype(np.float32),(41,41))>.999),S,1e9); i=j0-a0; return g[i:i+j1-j0].astype(np.float32),S[i:i+j1-j0].astype(np.float32),cd
def rabota(j0,j1,inj=None,por=4.5):
    G={b:polosa(b,j0,j1,180,inj) for b in BD}; cd=G['f220'][2]; O=[]
    for b in BD:
        g,S,_=G[b]; z=g/S
        for zn in (1,-1):
            q=zn*z; mf=maximum_filter(q,(7,int(7/cd)|1),mode=('nearest','wrap')); y,x=np.nonzero((q>por)&(mf==q))
            for a,c in zip(y,x):
                r=[b,zn,round(float((21600-c)*(-1/120.)*-1%360),4) if False else round(float((-(c+1-21601)/120.)%360),4),round(float(dec(j0+a)),4),int(j0+a),int(c)]
                for bb in BD: gg,SS,_=G[bb]; r+=[round(float(gg[a,c]*JY[bb]),2),round(float(min(SS[a,c],9e5)*JY[bb]),2)]
                O.append(r)
    return O,{b:float(np.median(G[b][1][G[b][1]<1e6]))*JY[b] if (G[b][1]<1e6).any() else None for b in BD}
if __name__=='__main__':
    out=sys.argv[1]; sdv=int(sys.argv[2]) if len(sys.argv)>2 else 0; F=open(out,'w'); ST=480; t0=time.time(); inj=None
    if len(sys.argv)>3:
        rn=np.random.default_rng(int(sys.argv[3])); n=600; yy=rn.integers(400,NY-400,n); xx=rn.integers(0,NX,n); d=rn.choice([1,1.5,2,2.5,3,4,6],n); T=rn.choice([.5,1.5,2.0],n); inj={b:[(int(y),int(x),-float((Bt(NU[b],Tc)-Bt(NU[b],t))*np.pi/4*(a*AM/60)**2*1e29)) for y,x,a,t in zip(yy,xx,d,T)] for b in BD}; json.dump([yy.tolist(),xx.tolist(),d.tolist(),T.tolist()],open(out+'.inj','w')); po=polosa; globals()['polosa']=lambda b,a,c,p,i=None: po(b,a,c,p,inj[b])
    if sdv: pm=M; globals()['M']=lambda n: np.roll(pm(n),sdv*{'f090':0,'f150':1,'f220':2}[n[:4]],1)
    for j in range(0,NY,ST):
        O,N=rabota(j,min(j+ST,NY)); F.write(json.dumps(dict(j=j,N=N,O=O))+'\n'); F.flush(); print(time.strftime('%H:%M:%S'),j,NY,round(dec(j+ST/2),1),len(O),{k:round(v,1) if v else v for k,v in N.items()},round(time.time()-t0),'s',flush=True)
    print('KONEC',flush=True)
