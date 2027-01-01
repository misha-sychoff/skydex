# N321 chten.py : chtenie nablyudenij XMM pn Timing, NuSTAR, NICER, RXTE -> baricentricheskie vremena fotonov (s dvizheniem sputnika), vspleski vyrezany
import os,sys,re,time,json,numpy as np,requests
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import nic
from scipy.interpolate import CubicSpline
C=299792.458; B0='https://nasa-heasarc.s3.amazonaws.com/'; UA={'User-Agent':'python-requests (citizen astronomy research)'}; S=requests.Session(); S.headers.update(UA)
REFS=dict(xmm=50814.0,nu=55197.000766018520,ni=56658.000777592592593,rx=49353.000696574074)
def vzyat(k):
    for po in range(4):
        try:
            q=S.get(B0+k,timeout=900)
            if q.status_code==200: return q.content
            if q.status_code==404: return None
        except Exception: pass
        time.sleep(2+3*po)
    return None
_Z={}
def zemlya(mis,t0,t1):
    from astropy.time import Time; from astropy.coordinates import get_body_barycentric
    g=np.arange(t0-7200.,t1+7201.,1800.); return CubicSpline(g,get_body_barycentric('earth',Time(REFS[mis]+g/86400.,format='mjd',scale='tt')).xyz.to_value('km').T)
def xmm_mesto(t0,t1):
    """barycentricheskij vektor XMM iz JPL Horizons, km"""
    from astropy.time import Time
    a,b=[Time(REFS['xmm']+x/86400.,format='mjd',scale='tt').tdb.strftime('%Y-%m-%d %H:%M') for x in (t0-1200,t1+1200)]
    q=dict(format='text',COMMAND="'-125989'",CENTER="'500@0'",MAKE_EPHEM='YES',EPHEM_TYPE='VECTORS',START_TIME=f"'{a}'",STOP_TIME=f"'{b}'",STEP_SIZE="'5 m'",REF_PLANE='FRAME',OUT_UNITS='KM-S',CSV_FORMAT='YES',VEC_TABLE='1')
    for po in range(4):
        try:
            r=S.get('https://ssd.jpl.nasa.gov/api/horizons.api',params=q,timeout=120).text
            if '$$SOE' in r: break
        except Exception: r=''
        time.sleep(4+4*po)
    w=[x.split(',') for x in r[r.index('$$SOE')+5:r.index('$$EOE')].strip().splitlines()]; m=np.array([[float(v) for v in (x[0],x[2],x[3],x[4])] for x in w]); return CubicSpline((m[:,0]-2400000.5-REFS['xmm'])*86400.,m[:,1:4])
def bez_vspleskov(t,G,k1=1.6,n1=8.,TK=512):
    """sortirovannye t (topocentr), GTI -> maska horoshih"""
    ok=np.zeros(len(t),bool); G=G[np.argsort(G[:,0])]; M=[list(G[0])]
    for x in G[1:]:
        if x[0]-M[-1][1]<2: M[-1][1]=max(x[1],M[-1][1])
        else: M.append(list(x))
    for g0,g1 in M:
        for j in range(max(1,int(np.ceil((g1-g0)/TK)))):
            a0=g0+j*TK; a1=min(a0+TK,g1); i0,i1=np.searchsorted(t,[a0,a1])
            if i1-i0<20: continue
            m=int(np.ceil(a1-a0)); s=np.minimum((t[i0:i1]-a0).astype(int),m-1); c=np.bincount(s,minlength=m); me=np.median(c); pl=c>max(k1*me,me+n1*np.sqrt(me+2)); g=np.ones(i1-i0,bool)
            if 0<pl.sum()<.4*len(c): pl=np.convolve(pl,np.ones(7),'same')>0; g=~pl[s]
            ok[i0:i1]=g
    return ok
def xmm(r):
    import xmmt
    b=vzyat(r['keys'][0]); t,pi,G,md=xmmt.fajl(b); del b
    if 'BURST' in str(md[2]).upper(): return None,str(md)+' burst'
    i=np.argsort(t,kind='stable'); t,pi=t[i],pi[i]; k=(pi>=500)&(pi<=8000); t=t[k]
    if len(t)<500: return None,str(md)+' malo'
    t=t[bez_vspleskov(t,G)]; n=nic.napr(r['ra'],r['dec']); w=np.arange(t[0]-20,t[-1]+21,10.); c=xmm_mesto(t[0],t[-1])(w)@n/C; return t+np.interp(t,w,c),str(md)
def orb(mis,t,to,Xo,n):
    u,i=np.unique(to,return_index=True); k=(t>u[0])&(t<u[-1]); t=t[k]; rI=CubicSpline(u,(Xo[i]@n)/C); E=zemlya(mis,t[0],t[-1]); return t,t+rI(t)+(E(t)@n)/C
def nu(r):
    import nust
    E=[]
    for m in 'AB':
        b=vzyat(f"{r['pap']}event_cl/nu{r['ob']}{m}01_cl.evt.gz")
        if b is None: continue
        q=nust.fajl(b,r['ra'],r['dec']); del b
        if len(q[0])>=100: E.append(q)
    if not E: return None,'net sobytij'
    t=np.sort(np.concatenate([q[0] for q in E])); t=t[bez_vspleskov(t,E[0][2])]; to,Xo=nic.orbita(vzyat(f"{r['pap']}auxil/nu{r['ob']}_orb.fits.gz")); return orb('nu',t,to,Xo,nic.napr(r['ra'],r['dec']))[1],str([q[3] for q in E])
def ni(r,pl=50,ph=1000):
    T=[]
    for k,p in zip(r['kk'],r['pp']):
        b=vzyat(k)
        if b is None: continue
        h,t,pi,d,G=nic.sobyt(b); del b; s=(pi>=pl)&(pi<=ph); t=np.sort(t[s]-1.0)
        if len(t)<200: continue
        t=t[bez_vspleskov(t,G-1.0,1.8)]; nid=p.rstrip('/').split('/')[-1]; o=vzyat(p+f'auxil/ni{nid}.orb.gz')
        if o is None or len(t)<200: continue
        to,Xo=nic.orbita(o); T.append(orb('ni',t,to,Xo,nic.napr(r['ra'],r['dec']))[1])
    return (np.sort(np.concatenate(T)),f'{len(T)} seansov') if T else (None,'net')
MASKI=dict(
 xmm=lambda f:(np.abs(f-167.644*np.round(f/167.644))<.35)|(np.abs(f-41.914*np.round(f/41.914))<.03)|((f>1134)&(f<1143))|((f>966)&(f<975)),
 nu=lambda f:((f>890.2)&(f<890.8)),
 ni=lambda f:((f>999.5)&(f<1000.3))|(np.abs(f-393.75)<.1)|(np.abs(f-787.5)<.1)|((f>60)&(f<72.5))|((f>109)&(f<112))|((f>164.8)&(f<166.7)),
 rx=lambda f:np.zeros(len(f),bool))
