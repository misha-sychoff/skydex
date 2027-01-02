# №350: покрытие мест вспышек снимками DECam до февраля 2015 (каталог NSC DR2: выдержки и кристаллы)
import requests,io,sys,time,os,numpy as np,pandas as pd
O=sys.argv[2]; os.makedirs(O,exist_ok=True); P=pd.read_csv(sys.argv[1]); H={'User-Agent':'python-requests (citizen astronomy research)'}
def tap(q,n=60):
    for k in range(n):
        try:
            r=requests.post('https://datalab.noirlab.edu/tap/sync',data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),timeout=280,headers=H); t=r.text
            if r.status_code==200 and not t.lstrip().startswith('<'): return pd.read_csv(io.StringIO(t))
            if 'ParseException' in t or 'does not exist' in t or 'BadSql' in t: print('OSHIBKA',t[t.find('ERROR'):][:400],flush=True); return None
            m='pool' if 'pool' in t else t[:150].replace('\n',' ')
        except Exception as e: m=repr(e)[:100]
        print(time.strftime('%H:%M:%S'),'popytka',k,m,flush=True); time.sleep(20+10*min(k,10))
    return None
f=O+'/exp.csv'
if not os.path.exists(f):
    a=tap("SELECT TOP 1 * FROM nsc_dr2.exposure"); print(list(a.columns),flush=True)
    b=tap("SELECT TOP 1 * FROM nsc_dr2.chip"); print(list(b.columns),flush=True)
    E=[]
    for r in range(128,234,10):
        e=tap(f"SELECT exposure,instrument,ra,dec,mjd,filter,exptime,fwhm,depth95 FROM nsc_dr2.exposure WHERE ra>={r} AND ra<{r+10} AND dec BETWEEN -6 AND 6 AND mjd<57100"); print(r,None if e is None else len(e),flush=True)
        if e is not None: E.append(e)
    pd.concat(E).to_csv(f,index=False)
E=pd.read_csv(f); print(len(E),E.groupby('instrument').size().to_dict(),flush=True)
ra=P.ra.values; de=P.de.values; s=[]
for i,e in enumerate(E.itertuples()):
    d=np.hypot((ra-e.ra)*np.cos(np.radians(e.dec)),de-e.dec); k=np.where(d<1.15)[0]
    for j in k: s.append((i,j))
s=np.array(s); nuzh=E.exposure.values[np.unique(s[:,0])]; print('par',len(s),'vyderzhek',len(nuzh),flush=True); np.save(O+'/pary.npy',s)
g=O+'/chip.csv'; C=[pd.read_csv(g)] if os.path.exists(g) else []; est=set(C[0].exposure) if C else set()
nuzh=[x for x in nuzh if x not in est]
for i in range(0,len(nuzh),40):
    q=','.join("'%s'"%x for x in nuzh[i:i+40]); c=tap(f"SELECT exposure,ccdnum,ra,dec,vra1,vdec1,vra2,vdec2,vra3,vdec3,vra4,vdec4,depth95 FROM nsc_dr2.chip WHERE exposure IN ({q})")
    if c is None: print('net',i,flush=True); continue
    C.append(c); pd.concat(C).to_csv(g,index=False)
    if i%400==0: print(time.strftime('%H:%M:%S'),i,len(nuzh),sum(map(len,C)),flush=True)
print('KONEC',flush=True)
