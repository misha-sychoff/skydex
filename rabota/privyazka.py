
"""privyazka.py: tochnaya geometriya kadra ShadowCam po ego zhe karte (S_map_raw.tif, obzornyj uroven')"""
import numpy as np, cv2, re, rasterio, os
R0=1737400.
def lola(x,y,jug):
    r=np.hypot(x,y); la=90-2*np.degrees(np.arctan(r/(2*R0))); lo=np.degrees(np.arctan2(x,y if jug else -y))%360; return lo,(-la if jug else la)
def poxy(lo,la,jug):
    la=np.where(jug,-np.asarray(la),la); r=2*R0*np.tan(np.radians((90-la)/2)); l=np.radians(lo); return r*np.sin(l),(r*np.cos(l) if jug else -r*np.cos(l))
def obzor(url,krat=30.):
    """obzornaya karta s pikselem blizko k krat metram; -> massiv (nan gde net), preobrazovanie, (lon_0,k) """
    with rasterio.open('/vsicurl/'+url) as S: ov=S.overviews(1); r=S.res[0]; nd=S.nodata
    lv=int(np.argmin([abs(np.log(r*o/krat)) for o in ov]))
    with rasterio.open('/vsicurl/'+url,OVERVIEW_LEVEL=lv) as S:
        z=S.read(1).astype(np.float32); p=S.crs.to_proj4(); T=S.transform
    lt=float(re.search(r'lat_ts=([-\d.]+)',p).group(1)) if 'lat_ts' in p else 90.; l0=float(re.search(r'lon_0=([-\d.]+)',p).group(1)); z[~np.isfinite(z)|(z<-1e30)]=np.nan
    return z,T,l0,(1+np.sin(np.radians(abs(lt))))/2
def vkartu(x,y,T,l0,k,jug):
    """moya polyarnaya (lon_0=0, k=1) -> piksel' obzornoj karty (stolbec, stroka), centry"""
    a=np.radians(l0); s,c=np.sin(a),np.cos(a)
    if jug: X=x*c-y*s; Y=x*s+y*c
    else: X=x*c+y*s; Y=-x*s+y*c
    X=X*k; Y=Y*k; return (X-T.c)/T.a-0.5,(Y-T.f)/T.e-0.5
def polosy(R):
    """ubrat' medlennyj fon i ustupy kanalov: vychest' po stolbcam gladkoe vdol' poleta"""
    g=np.isfinite(R).astype(np.float32); z=np.nan_to_num(R); s=lambda q:cv2.GaussianBlur(q,(1,0),sigmaX=0.01,sigmaY=10); m=s(z)/np.maximum(s(g),1e-3); d=np.where(g>0,R-m,0); return d
def kosr(R,M,md):
    """sdvig M otnositel'no R (stroki, stolbcy) v predelah md, i znachimost' """
    a=R-R.mean(); H,W=a.shape; b=M; r=cv2.matchTemplate(b.astype(np.float32),a[:,md[1]:W-md[1]].astype(np.float32),cv2.TM_CCOEFF_NORMED); i=np.unravel_index(np.argmax(r),r.shape); p=r[i]; q=r.copy(); q[max(0,i[0]-4):i[0]+5,max(0,i[1]-3):i[1]+4]=np.nan; s=np.nanstd(q); dy=dx=0.
    if 0<i[0]<r.shape[0]-1: l,c,u=r[i[0]-1,i[1]],p,r[i[0]+1,i[1]]; dy=0.5*(l-u)/(l-2*c+u-1e-9)
    if 0<i[1]<r.shape[1]-1: l,c,u=r[i[0],i[1]-1],p,r[i[0],i[1]+1]; dx=0.5*(l-u)/(l-2*c+u-1e-9)
    return i[0]+dy,i[1]+dx,float(p),float(p/(s+1e-9))
class Priv:
    """geometriya: (stroka,stolbec 0..3071) -> x,y"""
    def __init__(s,f0,N,jug): s.f0=f0; s.N=N; s.jug=jug; s.pr=np.zeros((4,)); s.pc=np.zeros((4,)); s.setka=None
    def sdv(s,r,c):
        u=np.asarray(r,float)/s.N-0.5; v=np.asarray(c,float)/3071.-0.5
        return s.pr[0]+s.pr[1]*u+s.pr[2]*u*u+s.pr[3]*u**3+s.pcr*v, s.pc[0]+s.pc[1]*u+s.pc[2]*u*u+s.pc[3]*u**3+s.pcc*v
    pcr=0.; pcc=0.
    def __call__(s,r,c):
        r=np.asarray(r,float); c=np.asarray(c,float); dr,dc=s.sdv(r,c); r2=r+dr; c2=c+dc
        if s.setka is not None:
            gr,gc,A,B=s.setka; i=np.interp(r,gr,np.arange(len(gr))); j=np.interp(c,gc,np.arange(len(gc))); i0=np.clip(i.astype(int),0,len(gr)-2); j0=np.clip(j.astype(int),0,len(gc)-2); a=i-i0; b=j-j0
            bi=lambda Z:(1-a)*(1-b)*Z[i0,j0]+a*(1-b)*Z[i0+1,j0]+(1-a)*b*Z[i0,j0+1]+a*b*Z[i0+1,j0+1]
            r2=r2+bi(A); c2=c2+bi(B)
        return s.f0(r2,c2)
def privyazat(MR,k,f0,url,jug,N,verb=False):
    """MR: kadr, usrednyonnyj po k strok/stolbcov (nan gde nasyshchenie); -> Priv, tablica svyazej"""
    z,T,l0,kk=obzor(url); H,W=MR.shape; P=Priv(f0,N,jug); RR=polosy(MR); O=[]
    rc=(np.arange(H)+.5)*k-.5; cc=(np.arange(W)+.5)*k-.5
    for (h,md,nc) in ((384,140,1),(256,24,1),(128,8,2),(96,5,3)):
        zr=np.arange(-md*k,0); rr=(np.arange(-md,H+md)+.5)*k-.5; G,C=np.meshgrid(rr,cc,indexing='ij'); xy=P(G,C); u,v=vkartu(xy[...,0],xy[...,1],T,l0,kk,jug); zz=np.where(np.isfinite(z),z,np.nan); g=cv2.remap(np.isfinite(z).astype(np.float32),u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderValue=0); M=cv2.remap(np.nan_to_num(z),u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderValue=0); M=np.where(g>.99,M/np.maximum(g,1e-3),np.nan); MM=polosy(M); O=[]; mc=6 if nc==1 else 4
        for r0 in range(0,H-h+1,h//2):
            for j in range(nc):
                c0=j*W//nc; c1=(j+1)*W//nc; a=RR[r0:r0+h,c0:c1]; b=MM[r0:r0+h+2*md,c0:c1]; ok=np.isfinite(MR[r0:r0+h,c0:c1]).mean()
                if ok<.6 or (b==0).mean()>.5: continue
                s=np.std(a)+1e-9; a=np.clip(a/s,-3,3); b=np.clip(b/(np.std(b)+1e-9),-3,3); y,x,p,zn=kosr(a,b,(md,mc)); O.append(((r0+h/2)*k,(c0+c1)/2*k,(y-md)*k,(x-mc)*k,p,zn))
        O=np.array(O); 
        if len(O)<4: return None,O
        g=(O[:,5]>7); 
        if verb: print(h,md,nc,'svyazej',len(O),'horoshih',int(g.sum()),'med sdvig',np.round(np.median(O[g][:,2:4],0),1) if g.sum() else '')
        if g.sum()<4: return None,O
        if nc<=2:
            u=O[:,0]/N-0.5; v=O[:,1]/3071.-0.5; n=1 if h==384 else (3 if h==256 else 4); A=np.stack([u**i for i in range(n)]+([v] if nc>1 else []),1)
            for it in range(6):
                sr,_,_,_=np.linalg.lstsq(A[g],O[g,2],rcond=None); sc,_,_,_=np.linalg.lstsq(A[g],O[g,3],rcond=None); er=O[:,2]-A@sr; ec=O[:,3]-A@sc; lim=max(6.,3*1.48*np.median(np.abs(er[g]))); lic=max(6.,3*1.48*np.median(np.abs(ec[g]))); g2=(O[:,5]>7)&(np.abs(er)<lim)&(np.abs(ec)<lic)
                if g2.sum()<4 or (g2==g).all(): break
                g=g2
            for i in range(n): P.pr[i]+=sr[i]; P.pc[i]+=sc[i]
            if nc>1: P.pcr+=sr[-1]; P.pcc+=sc[-1]
        else:
            g&=(np.abs(O[:,2])<60)&(np.abs(O[:,3])<60); gr=np.unique(O[:,0]); gc=np.unique(O[:,1]); A=np.full((len(gr),len(gc)),np.nan); B=A.copy()
            for o,q in zip(O,g):
                if q: A[np.searchsorted(gr,o[0]),np.searchsorted(gc,o[1])]=o[2]; B[np.searchsorted(gr,o[0]),np.searchsorted(gc,o[1])]=o[3]
            def zap(Z):
                Q=Z.copy()
                for i in range(len(Z)):
                    for j in range(Z.shape[1]):
                        w=Z[max(0,i-1):i+2,j]; Q[i,j]=np.nanmedian(w) if np.isfinite(w).any() else np.nan
                for j in range(Z.shape[1]):
                    f=np.isfinite(Q[:,j]); Q[:,j]=np.interp(np.arange(len(Q)),np.where(f)[0],Q[f,j]) if f.any() else 0.
                return Q
            import warnings
            with warnings.catch_warnings(): warnings.simplefilter('ignore'); P.setka=(gr,gc,zap(A),zap(B))
    return P,O

def geo2(q):
    """(stroka, stolbec) -> x,y: kraya kadra kak dugi bol'shogo kruga ot pervoj stroki do poslednej, ravnomerno po vremeni"""
    jug=q['center_latitude']<0; N=q['lines']-1
    def ed(k):
        lo,la=np.radians(q[k+'_longitude']),np.radians(q[k+'_latitude']); return np.array([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)])
    UL,UR,LR,LL=[ed(k) for k in ('upper_left','upper_right','lower_right','lower_left')]
    def sl(A,B,u):
        w=np.arccos(np.clip(A@B,-1,1)); return (np.sin((1-u)*w)[...,None]*A+np.sin(u*w)[...,None]*B)/np.sin(w)
    def f(r,c):
        u=np.asarray(r,float)/N; v=(np.asarray(c,float)/3071.)[...,None]; p=(1-v)*sl(UL,LL,u)+v*sl(UR,LR,u); p=p/np.linalg.norm(p,axis=-1,keepdims=True); s=-1. if jug else 1.; k=2*R0/(1+s*p[...,2]); return np.stack([k*p[...,1],k*p[...,0]*(1. if jug else -1.)],-1)
    return f
