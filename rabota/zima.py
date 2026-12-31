# N309 chast' 2: tochki s profilem kamery v tyomnyh mestah dlinnyh snimkov ShadowCam (syroj 8 bit)
import os,sys,json,time,numpy as np,cv2; sys.path.insert(0,'/content/luna'); import ogni
cv2.setNumThreads(1)
def bt_(xt,bt):
    bt=list(bt)
    if xt[1]==32 and xt[2]==136 and bt[2]==8: bt[2]=25
    return bt
SG=.56; g1=np.exp(-.5*(np.arange(-1,2)/SG)**2); g1/=g1.sum(); K3=np.outer(g1,g1).astype(np.float32); KN=float(np.sqrt((K3**2).sum()))
def temn(a,m):
    """tyomnyj uroven' kazhdogo iz 6 kanalov: nizkij procentil' sglazhennogo kadra"""
    d=m[a[::16]][:,ogni.SC]; O=np.empty(3072,np.float32)
    for k in range(6):
        q=d[:,k*512:(k+1)*512]; n=len(q)//16*16; s=q[:n].reshape(n//16,16,16,32).mean((1,3)); O[k*512:(k+1)*512]=np.percentile(s,1)
    return O
def tochki(a,xt,bt,por=8.,fonmax=6.,B=4096,maks=4000,vv=None):
    """-> spisok (stroka, stolbec, z, potok 3x3 v otschyotah, dolya centra, sosedi, kol'co, fon nad tyomnym, shum), dolya tyomnoj ploshchadi"""
    m,w=ogni.tabl(xt,bt_(xt,bt)); td=temn(a,m); T=len(a); O=[]; pl=0
    for y in range(0,T,B):
        y0=max(0,y-24); y1=min(T,y+B+24); u=a[y0:y1][:,ogni.SC]; D=m[u]-td; D=D.astype(np.float32)
        b11=cv2.boxFilter(D,-1,(13,13),normalize=False); b5=cv2.boxFilter(D,-1,(5,5),normalize=False); bg=(b11-b5)/144.; D2=np.minimum(D-bg,12.)**2; v=(cv2.boxFilter(D2,-1,(13,13),normalize=False)-cv2.boxFilter(D2,-1,(5,5),normalize=False))/144.; s=np.sqrt(np.maximum(v,1.6**2)); fo=cv2.blur(np.minimum(D,200.),(41,41)); C=D-bg; Z=cv2.filter2D(C,-1,K3)/(s*KN); ok=(fo<fonmax)&(cv2.dilate((u==255).astype(np.uint8),np.ones((61,61),np.uint8))==0); ok[:,:3]=False; ok[:,-3:]=False; pl+=int(ok[y-y0:y-y0+B].sum())
        P=ok&(Z>por)&(Z>=cv2.dilate(Z,np.ones((5,5),np.uint8))); i=np.argwhere(P)
        for r,c in i:
            if not(y<=r+y0<y+B) or r<4 or r>=len(D)-4 or c<4 or c>=3068: continue
            q=C[r-1:r+2,c-1:c+2]; f=float(q.sum()); kr=C[r-3:r+4,c-3:c+4].copy(); kr[1:6,1:6]=0; O.append((int(r+y0),int(c),round(float(Z[r,c]),1),round(f,1),round(float(q[1,1]/max(f,1e-3)),2),round(float(np.sort([q[0,1],q[2,1],q[1,0],q[1,2]])[-2]/max(q[1,1],1e-3)),2),round(float(kr.sum()/24/max(q[1,1],1e-3)),2),round(float(bg[r,c]),1),round(float(s[r,c]),2)))
    O.sort(key=lambda o:-o[2]); return O[:maks],pl/(T*3072.),len(O)
def geo(q):
    """funkciya (stroka, stolbec) -> x,y v polyarnoj proekcii: ugly i centr iz tablicy"""
    jug=q['center_latitude']<0
    def st(lo,la): R=1737400.; la=-la if jug else la; r=2*R*np.tan(np.radians((90-la)/2)); l=np.radians(lo); return np.array([r*np.sin(l),(r*np.cos(l) if jug else -r*np.cos(l))])
    UL,UR,LR,LL,C=[st(q[k+'_longitude'],q[k+'_latitude']) for k in ('upper_left','upper_right','lower_right','lower_left','center')]; d=C-(UL+UR+LL+LR)/4; N=q['lines']-1
    def f(r,c):
        u=np.asarray(r)/N; v=np.asarray(c)/3071.; u=u[...,None]; v=v[...,None]; return (1-u)*((1-v)*UL+v*UR)+u*((1-v)*LL+v*LR)+4*u*(1-u)*d
    return f

def nol(a,m):
    """istinnyj nol' kazhdogo kanala: 8 zakrytyh stolbcov plyus temnovoj tok 0.6"""
    n=max(1,len(a)//1024); O=np.empty(3072,np.float32)
    for k in range(6):
        b=m[a[:n*1024,k*524+2:k*524+10]] if len(a)>=1024 else m[a[:,k*524+2:k*524+10]]
        q=b.reshape(n,-1).mean(1) if len(a)>=1024 else np.array([b.mean()]); q=np.sort(q); O[k*512:(k+1)*512]=np.median(q[:max(1,(len(q)+1)//2)])+.6
    return O
