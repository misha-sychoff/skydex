# N334 nisut.py <papka> <ra> <dec> <PImin> <PImax> <spisok obs cherez zapyatuyu> : NICER -> baricentricheskie vremena (s ot 2014-01-01 UTC, TDB), npz t,p(=0),g
import sys,os,time,numpy as np; sys.path.insert(0,'/content/orb'); from chten import vzyat,nic,orb,bez_vspleskov
from multiprocessing import get_context
def odin(a):
    o,out,ra,dec,p0,p1=a; nid=o.split('/')[-1]; f=f'{out}/{nid}.npz'
    if os.path.exists(f): return nid,'est'
    try:
        b=vzyat(f'nicer/data/obs/{o}/xti/event_cl/ni{nid}_0mpu7_cl.evt.gz')
        if b is None: return nid,'net'
        h,t,pi,d,G=nic.sobyt(b); del b; s=(pi>=p0)&(pi<=p1); t=t[s]-1.0; t=np.sort(t); G=G-1.0
        if len(t)<1000: return nid,'malo'
        ob=vzyat(f'nicer/data/obs/{o}/auxil/ni{nid}.orb.gz'); to,Xo=nic.orbita(ob); n=nic.napr(ra,dec); q=orb('ni',t,to,Xo,n)[1]; x=np.clip(G.ravel(),t[0],t[-1]); g=np.interp(x,t,q).reshape(G.shape); np.savez(f,t=np.sort(q),p=np.zeros(len(q),np.int16),g=g); return nid,f'ok {len(q)}'
    except Exception as e: return nid,repr(e)[:150]
if __name__=='__main__':
    out,ra,dec,p0,p1=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); os.makedirs(out,exist_ok=True); L=[(o,out,ra,dec,p0,p1) for o in sys.argv[6].split(',')]; t0=time.time()
    with get_context('spawn').Pool(3) as p:
        for i,(n,s) in enumerate(p.imap_unordered(odin,L),1): print(time.strftime('%H:%M:%S'),i,'iz',len(L),n,s,flush=True)
    print('KONEC',round(time.time()-t0),flush=True)
