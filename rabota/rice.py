# bystroe chtenie warps Pan-STARRS: RICE_1 i GZIP_1, srazu s gruppirovkoj pikselej i fonom (numba)
import io,zlib,numpy as np
from numba import njit
from astropy.io import fits
@njit(cache=True,nogil=True)
def rice_stroka(b,p,L,n,o):
    """odna stroka RICE_1, BYTEPIX=2, blok 32 -> int16"""
    e=p+L; last=(np.int32(b[p])<<8)|np.int32(b[p+1]); p+=2; acc=np.uint64(0); nb=0; i=0; U=np.uint64
    while i<n:
        while nb<=48 and p<e: acc=(acc<<U(8))|U(b[p]); p+=1; nb+=8
        fs=int((acc>>U(nb-4))&U(15))-1; nb-=4; k=min(32,n-i)
        if fs<0:
            for j in range(k): o[i+j]=np.int16(((last+32768)&65535)-32768)
        elif fs==14:
            for j in range(k):
                while nb<=48 and p<e: acc=(acc<<U(8))|U(b[p]); p+=1; nb+=8
                d=int((acc>>U(nb-16))&U(65535)); nb-=16; d=(d>>1) if (d&1)==0 else ~(d>>1); last=(last+d)&65535; o[i+j]=np.int16(((last+32768)&65535)-32768)
        else:
            m=U((1<<fs)-1)
            for j in range(k):
                z=0
                while True:
                    while nb<=48 and p<e: acc=(acc<<U(8))|U(b[p]); p+=1; nb+=8
                    if (acc>>U(nb-1))&U(1): nb-=1; break
                    nb-=1; z+=1
                    if z>70000: return -1
                while nb<=48 and p<e: acc=(acc<<U(8))|U(b[p]); p+=1; nb+=8
                d=(z<<fs)|int((acc>>U(nb-fs))&m) if fs>0 else z
                nb-=fs; d=(d>>1) if (d&1)==0 else ~(d>>1); last=(last+d)&65535; o[i+j]=np.int16(((last+32768)&65535)-32768)
        i+=k
    return 0
@njit(cache=True,nogil=True)
def sobrat(b,OF,LN,nx,ny,bz,bs,blank,M,g,plo,mya):
    gy,gx=ny//g,nx//g; X=np.zeros((gy,gx),np.float32); N=np.zeros((gy,gx),np.int32); F=np.zeros((gy,gx),np.int32); r=np.empty(nx,np.int16); nn=g*g
    for y in range(gy*g):
        if rice_stroka(b,OF[y],LN[y],nx,r)<0: return X,N.astype(np.uint8),F.astype(np.uint8),-1
        j=y//g; my=M[y]
        for x in range(gx*g):
            m=my[x]; q=r[x]
            if q==blank or (m&plo): continue
            i=x//g; X[j,i]+=q; N[j,i]+=1
            if m&mya: F[j,i]+=1
    V=np.zeros((gy,gx),np.uint8); W=np.zeros((gy,gx),np.uint8)
    for j in range(gy):
        for i in range(gx):
            n=N[j,i]; X[j,i]=(X[j,i]/n*bs+bz)*nn if 2*n>=nn else np.nan; V[j,i]=int(round(15.*n/nn)); W[j,i]=int(round(15.*F[j,i]/nn))
    return X,V,W,0
def chit_warp(ri,rm,g,plo,mya):
    h=fits.open(io.BytesIO(ri),disable_image_compression=True); H=h[1].header; o=h[1].fileinfo()['datLoc']; ny=H['NAXIS2']; w=H['NAXIS1']; b=np.frombuffer(ri,np.uint8); d=np.frombuffer(ri,'>i4',count=ny*w//4,offset=o).reshape(ny,w//4); hp=o+H.get('THEAP',w*ny)
    hm=fits.open(io.BytesIO(rm),disable_image_compression=True); Hm=hm[1].header; om=hm[1].fileinfo()['datLoc']; wm=Hm['NAXIS1']; dm=np.frombuffer(rm,'>i4',count=ny*wm//4,offset=om).reshape(ny,wm//4); hpm=om+Hm.get('THEAP',wm*ny); nx=H['ZNAXIS1']
    assert H['ZCMPTYPE']=='RICE_1' and H['ZTILE1']==nx and Hm['ZCMPTYPE']=='GZIP_1' and Hm['ZNAXIS1']==nx and Hm['NAXIS2']==ny, 'drugoe szhatie'
    bzm=int(Hm.get('BZERO',0)); M=np.empty((ny,nx),np.uint16); mv=memoryview(rm)
    for y in range(ny): L,q=int(dm[y,0]),int(dm[y,1]); M[y]=(np.frombuffer(zlib.decompress(mv[hpm+q:hpm+q+L],47),'>i2' if Hm['ZBITPIX']==16 else '>u1').astype(np.int32)+bzm).astype(np.uint16)
    X,V,F,e=sobrat(b,(d[:,1].astype(np.int64)+hp),d[:,0].astype(np.int64),nx,ny,float(H.get('BZERO',0)),float(H.get('BSCALE',1)),int(H.get('ZBLANK',H.get('BLANK',-99999))),M,g,plo,mya)
    if e: raise ValueError('rice')
    return X,V,F,H,(ny,nx)
@njit(cache=True,nogil=True)
def kletki(X,t):
    ny,nx=X.shape; ky,kx=max(1,ny//t),max(1,nx//t); m=np.full((ky,kx),np.nan,np.float32); s=m.copy(); a=np.empty((t+t)*(t+t),np.float32)
    for j in range(ky):
        for i in range(kx):
            n=0
            for y in range(j*ny//ky,(j+1)*ny//ky):
                for x in range(i*nx//kx,(i+1)*nx//kx):
                    if np.isfinite(X[y,x]): a[n]=X[y,x]; n+=1
            if n<t*t//6: continue
            b=np.sort(a[:n]); lo=0; hi=n; q=0.; d=0.
            for _ in range(4):
                k=hi-lo; q=b[lo+k//2]; d=(b[lo+int(k*.8413)]-b[lo+int(k*.1587)])/2; d=min(d,q-b[lo+int(k*.1587)])   # shum po nizhnej polovine: verh isportil zvezdy
                l2=np.searchsorted(b[:n],q-3*d); h2=np.searchsorted(b[:n],q+3*d)
                if l2==lo and h2==hi: break
                lo,hi=l2,h2
            m[j,i]=q; s[j,i]=d*1.01
    return m,s
@njit(cache=True,nogil=True)
def gladko(m,ny,nx):
    ky,kx=m.shape; o=np.empty((ny,nx),np.float32)
    for y in range(ny):
        v=min(max((y+.5)*ky/ny-.5,0.),ky-1.); j=min(int(v),max(ky-2,0)); fy=v-j; j1=min(j+1,ky-1)
        for x in range(nx):
            u=min(max((x+.5)*kx/nx-.5,0.),kx-1.); i=min(int(u),max(kx-2,0)); fx=u-i; i1=min(i+1,kx-1)
            o[y,x]=(m[j,i]*(1-fx)+m[j,i1]*fx)*(1-fy)+(m[j1,i]*(1-fx)+m[j1,i1]*fx)*fy
    return o
def fon(X,t=48):
    m,s=kletki(X,t); k=np.isfinite(m)
    if not k.any(): return None,None
    from scipy.ndimage import median_filter
    for A in (m,s): A[~k]=np.median(A[k])
    m=median_filter(m,3); s=median_filter(s,3); return gladko(m.astype(np.float32),*X.shape),gladko(s.astype(np.float32),*X.shape)
