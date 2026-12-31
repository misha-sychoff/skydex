# N314: sob_bari.py <spisok.parquet> <gid> <vyhod.npz> <processov> [ra dec] : vse sobytiya celi, privedyonnye k baricentru (TDB, s ot MET-nolya), s zaderzhkami Rjomera (stanciya+Zemlya), Ejnshtejna i Shapiro
import sys,os,time,numpy as np,pandas as pd,requests
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import nic,volchok2 as v2
from multiprocessing import get_context
EPH=os.environ.get('EPH','builtin')
def uzly(m0,m1):
    from astropy.time import Time; from astropy.coordinates import get_body_barycentric,solar_system_ephemeris
    g=np.arange(m0,m1,3600.); t=Time(56658+0.000777592592592593+g/86400.,format='mjd',scale='tt'); t2=Time(np.full(len(g),56658.),0.000777592592592593+g/86400.,format='mjd',scale='tt')
    with solar_system_ephemeris.set(EPH): e=get_body_barycentric('earth',t).xyz.to_value('km').T; s=get_body_barycentric('sun',t).xyz.to_value('km').T
    dt=((t2.tdb.jd1-t2.tt.jd1)+(t2.tdb.jd2-t2.tt.jd2))*86400.
    return g,e,s,dt
def odin(a):
    r,ra,dec=a
    try:
        S=requests.Session(); S.headers.update({'User-Agent':'python-requests (citizen astronomy research)'})
        for po in range(4):
            b=S.get(v2.B0+r['k'],timeout=600)
            if b.status_code==200: break
            time.sleep(3)
        nid=r['p'].rstrip('/').split('/')[-1]; o=S.get(v2.B0+r['p']+f'auxil/ni{nid}.orb.gz',timeout=60).content
        h,t,pi,dd,G=nic.sobyt(b.content); q=np.argsort(t,kind='stable'); t=t[q]; pi=pi[q]; dd=dd[q]; to,Xo=nic.orbita(o); from scipy.interpolate import CubicSpline
        n=nic.napr(ra,dec); u,i=np.unique(to,return_index=True); rI=CubicSpline(u,(Xo[i]@n)/nic.C); g,E,Su,dt=uzly(t[0]-20000,t[-1]+20000); rE=CubicSpline(g,(E@n)/nic.C); d=E-Su; rs=np.linalg.norm(d,axis=1); sh=CubicSpline(g,9.8509819e-6*np.log(1+(d@n)/rs)); ei=CubicSpline(g,dt)
        w=np.arange(np.floor(t[0])-1,t[-1]+2,1.); w=w[(w>=u[0])&(w<=u[-1])]; c=rI(w)+rE(w)+sh(w)+ei(w); s=(t>=w[0])&(t<=w[-1])&(pi>=20)&(pi<=1200)
        return nid,t[s],np.interp(t[s],w,c),pi[s].astype(np.int16),dd[s].astype(np.int8),G,h.get('RA_OBJ'),h.get('DEC_OBJ'),h.get('RA_PNT') or h.get('RA_NOM'),h.get('DEC_PNT') or h.get('DEC_NOM')
    except Exception as ex: return (r['p'],repr(ex)[:200])
if __name__=='__main__':
    L=pd.read_parquet(sys.argv[1]); L=L[(L.gid==int(sys.argv[2]))]; ra,dec=(float(sys.argv[5]),float(sys.argv[6])) if len(sys.argv)>6 else (float(L.ra.median()),float(L.dec.median())); print(len(L),'nabl',ra,dec,EPH,flush=True)
    with get_context('spawn').Pool(int(sys.argv[4])) as p: O=p.map(odin,[(r._asdict(),ra,dec) for r in L[['p','k','sz','ra','dec']].itertuples(index=False)],chunksize=1)
    bad=[x for x in O if len(x)==2]; O=[x for x in O if len(x)>2]; O.sort(key=lambda x:x[1][0]); print('oshibok',len(bad),bad[:2]); print('koordinaty v shapkah',set((x[6],x[7]) for x in O)); 
    np.savez(sys.argv[3],t=np.concatenate([x[1] for x in O]),c=np.concatenate([x[2] for x in O]),pi=np.concatenate([x[3] for x in O]),d=np.concatenate([x[4] for x in O]),io=np.concatenate([np.full(len(x[1]),i,np.int16) for i,x in enumerate(O)]),obs=np.array([x[0] for x in O]),G=np.concatenate([x[5] for x in O]),iG=np.concatenate([np.full(len(x[5]),i,np.int16) for i,x in enumerate(O)]),radec=np.array([ra,dec])); print('sobytij',sum(len(x[1]) for x in O),'KONEC',flush=True)
