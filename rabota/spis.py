
import requests,zlib,time,numpy as np,pandas as pd,concurrent.futures as cf,xml.etree.ElementTree as ET
from requests.adapters import HTTPAdapter
UA={'User-Agent':'python-requests (citizen astronomy research)'}; B0='https://nasa-heasarc.s3.amazonaws.com/'
s=requests.Session(); s.mount('https://',HTTPAdapter(pool_connections=48,pool_maxsize=48,max_retries=3)); s.headers.update(UA)
def ls(pref):
    P=[];tok=None
    while True:
        p={'list-type':'2','prefix':pref,'delimiter':'/','max-keys':'1000'}
        if tok: p['continuation-token']=tok
        x=ET.fromstring(s.get(B0,params=p,timeout=60).content); ns={'a':x.tag.split('}')[0][1:]}; P+=[k.find('a:Prefix',ns).text for k in x.findall('a:CommonPrefixes',ns)]
        if x.find('a:IsTruncated',ns).text!='true': return P
        tok=x.find('a:NextContinuationToken',ns).text
def sh(p):
    n=p.rstrip('/').split('/')[-1]; k=p+f'xti/event_cl/ni{n}_0mpu7_cl.evt.gz'
    for _ in range(3):
        try:
            r=s.get(B0+k,headers={'Range':'bytes=0-23999'},timeout=40)
            if r.status_code not in (200,206): return None
            sz=int(r.headers.get('Content-Range','0/0').split('/')[-1] or 0); t=zlib.decompressobj(31).decompress(r.content); h={}
            for i in range(0,len(t)-80,80):
                c=t[i:i+80]
                if c[8:10]==b'= ': h[c[:8].decode('ascii','ignore').strip()]=c[10:].decode('ascii','ignore').split(' /')[0].strip().strip("'").strip()
            f=lambda a: float(h.get(a,'nan') or 'nan'); return dict(p=p,k=k,sz=sz,obj=h.get('OBJECT',''),ra=f('RA_OBJ'),dec=f('DEC_OBJ'),n=int(f('NAXIS2')),exp=f('EXPOSURE'),t0=f('TSTART'),t1=f('TSTOP'),dat=h.get('DATE-OBS',''))
        except Exception as e: time.sleep(1)
    return None
with cf.ThreadPoolExecutor(12) as ex: O=[x for L in ex.map(ls,ls('nicer/data/obs/')) for x in L]
print(len(O),flush=True)
with cf.ThreadPoolExecutor(40) as ex: R=[r for r in ex.map(sh,O) if r]
T=pd.DataFrame(R); T.to_parquet('/content/ni/vse.parquet'); T0=T[(T.exp>0)&(T.n>0)&T.ra.notna()&T.dec.notna()].copy(); T0['gid']=T0.groupby([np.round(T0.ra*np.cos(np.radians(T0.dec))/0.02).astype(int),np.round(T0.dec/0.02).astype(int)],sort=False).ngroup(); T0=T0.sort_values(['gid','t0']); T0.to_parquet('/content/ni/spisok.parquet'); print('KONEC',len(T0),T0.gid.nunique(),T0.sz.sum()/1e12,flush=True)
