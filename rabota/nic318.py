
import zlib,re,numpy as np
C=299792.458
T_={'D':'>f8','E':'>f4','J':'>i4','I':'>i2','K':'>i8','B':'u1','L':'u1','X':'u1','A':'S1'}
def raspak(b): return zlib.decompress(b,31) if b[:2]==b'\x1f\x8b' else b
def tablicy(b):
    """vse binarnye tablicy FITS: [(imya, shapka, massiv)]"""
    p=0;O=[]
    while p+2880<=len(b):
        h={};q=p;konec=False
        while not konec:
            blk=b[q:q+2880]
            if len(blk)<2880: return O
            for i in range(0,2880,80):
                c=blk[i:i+80]
                if c[:8]==b'END     ': konec=True;break
                if c[8:10]==b'= ':
                    v=c[10:].decode('ascii','ignore'); v=(v[:v.index("'",v.index("'")+1)+1] if v.count("'")>1 else v) if v.lstrip().startswith("'") else v.split('/')[0]
                    h[c[:8].decode('ascii','ignore').strip()]=v.strip().strip("'").strip()
            q+=2880
        nx=int(h.get('NAXIS',0)); sz=0
        if nx:
            sz=abs(int(h['BITPIX']))//8
            for k in range(nx): sz*=int(h['NAXIS%d'%(k+1)])
            sz+=int(h.get('PCOUNT',0) or 0)
        if h.get('XTENSION','').startswith('BINTABLE'):
            f=[]
            for k in range(1,int(h['TFIELDS'])+1):
                m=re.match(r'(\d*)([A-Z])',h['TFORM%d'%k]); r=int(m.group(1) or 1); t=m.group(2); n=h.get('TTYPE%d'%k,'c%d'%k)
                if t=='X': r=(r+7)//8
                if t=='A': f.append((n,'S%d'%r)); continue
                f.append((n,T_[t]) if r==1 else (n,T_[t],(r,)))
            dt=np.dtype(f); nr=int(h['NAXIS2']); assert dt.itemsize==int(h['NAXIS1']),(dt.itemsize,h['NAXIS1'])
            O.append((h.get('EXTNAME',''),h,np.frombuffer(b,dt,nr,q)))
        p=q+(sz+2879)//2880*2880
    return O
def sobyt(b):
    T=tablicy(raspak(b)); e=[x for x in T if x[0]=='EVENTS'][0]; g=[x for x in T if x[0].startswith('GTI')]
    a=e[2]; h=e[1]; t=a['TIME'].astype('f8'); pi=a['PI'].astype(np.int32); d=a['DET_ID'].astype(np.int16)
    G=np.stack([g[0][2]['START'].astype('f8'),g[0][2]['STOP'].astype('f8')],1) if g else np.array([[t[0],t[-1]]])
    return h,t,pi,d,G
def orbita(b):
    T=tablicy(raspak(b)); o=[x for x in T if 'TIME' in (x[2].dtype.names or ())][0]; a=o[2]; n=a.dtype.names
    X=np.stack([a['X'],a['Y'],a['Z']],1).astype('f8') if 'X' in n else a['POSITION'].astype('f8')
    if np.median(np.linalg.norm(X,axis=1))>1e6: X=X/1000.
    return a['TIME'].astype('f8'),X
def zemlya_uzly(m0,m1):
    from astropy.time import Time; from astropy.coordinates import get_body_barycentric
    g=np.arange(m0,m1,7200.); t=Time(56658+0.000777592592592593+g/86400.,format='mjd',scale='tt'); return g,get_body_barycentric('earth',t).xyz.to_value('km').T
def napr(ra,dec):
    a,d=np.radians([ra,dec]); return np.array([np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)])
