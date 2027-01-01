# xorb.py : nastoyashchaya orbita XMM iz ODF (*ROS.ASC), a ne iz Horizons. -> barycentricheskij vektor sputnika, km, ot sekund TT s MJD 50814.0
import re,gzip,numpy as np,sys; sys.path.insert(0,'/content/orb'); import chten as H
from scipy.interpolate import CubicHermiteSpline
from astropy.time import Time; from astropy.coordinates import get_body_barycentric_posvel
def spisok(ob):
    r=H.S.get(H.B0,params={'list-type':'2','prefix':f'xmm/data/rev0/{ob}/ODF/','max-keys':'1000'},timeout=60).text; K=re.findall(r'<Key>([^<]+)</Key>',r); m=re.search(r'<NextContinuationToken>([^<]+)<',r)
    while m: r=H.S.get(H.B0,params={'list-type':'2','prefix':f'xmm/data/rev0/{ob}/ODF/','max-keys':'1000','continuation-token':m.group(1)},timeout=60).text; K+=re.findall(r'<Key>([^<]+)</Key>',r); m=re.search(r'<NextContinuationToken>([^<]+)<',r)
    return K
def geo(ob):
    """geocentricheskie uzly: t (s TT ot 50814.0), XYZ km, V km/s"""
    K=[k for k in spisok(ob) if re.search(r'ROS\.ASC',k)] or [k for k in spisok(ob) if re.search(r'POS\.ASC',k)]
    if not K: raise RuntimeError('net fajla orbity '+ob)
    T=[];S=[]
    for k in K:
        b=H.vzyat(k); b=(gzip.decompress(b) if k.endswith('.gz') else b).decode('latin1'); e=None
        for l in b.split('\n'):
            if l[:3]=='260': e=float(l.split()[3])
            elif l[:3]=='300' and e is not None: v=[float(x) for x in re.findall(r'-?\d+\.\d+',l)[:6]]; T.append(e); S.append(v); e=None
    T=np.array(T)+51544.0; S=np.array(S); i=np.argsort(T); T,S=T[i],S[i]; u=np.r_[True,np.diff(T)>1e-7]; T,S=T[u],S[u]; tt=Time(T,format='mjd',scale='utc').tt; return (tt.mjd-50814.0)*86400.,S[:,:3],S[:,3:],K
def baric(ob):
    t,X,V,K=geo(ob); g=CubicHermiteSpline(t,X,V)
    def f(w):
        w=np.asarray(w,float); a=np.arange(w.min()-1800,w.max()+1801,900.); p,v=get_body_barycentric_posvel('earth',Time(50814.0+a/86400.,format='mjd',scale='tt')); E=CubicHermiteSpline(a,p.xyz.to_value('km').T,v.xyz.to_value('km/s').T); return E(w)+g(w)
    f.t0,f.t1,f.fajl=t[0],t[-1],K; return f
