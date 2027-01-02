# N343 vtoroj343.py : chto videli drugie teleskopy v teh zhe mestah. python3 vtoroj343.py <spisok.csv: nn,ra,de> <papka vyhoda> [chasti: ptf,ptfk,nsc,sdss,ztf,cadc]
# ptf - vse otdel'nye izmereniya PTF (IRSA, ptf_sources); ptfk - vse snimki PTF v etih mestah (pokrytie); nsc - izmereniya DECam/Bok/Mosaic (NSC DR2); sdss - spektry SDSS/BOSS/eBOSS s datoj; ztf - obektny trevog ZTF (ALeRCE); cadc - snimki CFHT, HST, Gemini i dr.
import sys,io,os,time,json,threading,requests,numpy as np,pandas as pd
UA='python-requests (citizen astronomy research)'
def ses(): s=requests.Session(); s.headers['User-Agent']=UA; return s
def vot(L): return '<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE><FIELD name="nn" datatype="int"/><FIELD name="ura" datatype="double" unit="deg"/><FIELD name="ude" datatype="double" unit="deg"/><DATA><TABLEDATA>'+''.join(f'<TR><TD>{n}</TD><TD>{a:.6f}</TD><TD>{b:.6f}</TD></TR>' for n,a,b in L)+'</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>'
def irsa(s,q,L=None,t=590):
    d=dict(QUERY=q,FORMAT='csv')
    r=s.post('https://irsa.ipac.caltech.edu/TAP/sync',data=dict(d,UPLOAD='mt,param:tb'),files=dict(tb=('t.xml',vot(L),'application/x-votable+xml')),timeout=t) if L else s.get('https://irsa.ipac.caltech.edu/TAP/sync',params=d,timeout=t)
    if r.status_code!=200 or r.text.lstrip().startswith('<'): raise IOError(f'{r.status_code} {r.text[:60]} {r.text[-400:-100]}')
    return pd.read_csv(io.StringIO(r.text))
def dl(s,q,t=300):
    r=s.post('https://datalab.noirlab.edu/tap/sync',data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),timeout=t)
    if r.status_code!=200 or r.text.lstrip().startswith('<'): raise IOError(f'{r.status_code} {r.text[-250:]}')
    return pd.read_csv(io.StringIO(r.text))
def popyt(f,*a,n=4,**k):
    for i in range(n):
        try: return f(*a,**k)
        except Exception as e: err=repr(e)[:260]; time.sleep(10+25*i)
    raise IOError(err)
def log(*a): print(time.strftime('%H:%M:%S',time.gmtime()),*a,flush=True)
def sohr(R,f):
    R=[r for r in R if r is not None and len(r)]
    if R: pd.concat(R,ignore_index=True).to_csv(f,index=False)
def blizh(q,P,a,d,r):
    o=[]
    for x in P.itertuples():
        s=np.hypot((q[a]-x.ra)*np.cos(np.radians(x.de)),q[d]-x.de)*3600; j=s<r
        if j.any(): o.append(q[j].assign(nn=x.nn,rs=s[j].round(2)))
    return pd.concat(o) if o else pd.DataFrame()
def ptf(D,p,n=250,r=2.5):
    s=ses(); R=[]
    for i in range(0,len(D),n):
        L=[(x.nn,x.ra,x.de) for x in D.iloc[i:i+n].itertuples()]; t0=time.time()
        try: q=popyt(irsa,s,f"SELECT t.nn,p.obsmjd,p.fid,p.ra,p.dec,p.mag_auto,p.magerr_auto,p.mag_aper_2,p.magerr_aper_2,p.limitmag,p.fwhmsex,p.class_star,p.flags,p.goodflag,p.pid FROM ptf_sources AS p, TAP_UPLOAD.mt AS t WHERE CONTAINS(POINT('ICRS',p.ra,p.dec),CIRCLE('ICRS',t.ura,t.ude,{r/3600:.6f}))=1",L); R.append(q); sohr(R,p+'/ptf.csv'); log('ptf',i+len(L),len(D),len(q),round(time.time()-t0))
        except Exception as e: log('ptf osh',i,repr(e)[:400])
def ptfk(D,p,sh=6.):
    s=ses(); k=D.copy(); k['rb']=np.floor(k.ra/sh).astype(int); k['db']=np.floor(k.de/sh).astype(int); R=[]
    for (a,b),P in k.groupby(['rb','db']):
        t0=time.time()
        try:
            q=popyt(irsa,s,f"SELECT obsmjd,fid,ccdid,seeing,pid,ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4 FROM ptf.ptf_procimg WHERE ra BETWEEN {a*sh-1} AND {a*sh+sh+1} AND dec BETWEEN {b*sh-1} AND {b*sh+sh+1}"); ra=q[[f'ra{i}' for i in(1,2,3,4)]].to_numpy(float); de=q[[f'dec{i}' for i in(1,2,3,4)]].to_numpy(float); a0,a1,d0,d1=ra.min(1),ra.max(1),de.min(1),de.max(1)
            for x in P.itertuples():
                j=(a0+.003<x.ra)&(x.ra<a1-.003)&(d0+.003<x.de)&(x.de<d1-.003); R.append(q.loc[j,['obsmjd','fid','ccdid','seeing','pid']].assign(nn=x.nn))
            sohr(R,p+'/ptfk.csv'); log('ptfk',a,b,len(q),'snimkov, mest',len(P),round(time.time()-t0))
        except Exception as e: log('ptfk osh',a,b,repr(e)[:400])
def nsc(D,p,n=20,r=2.):
    s=ses(); O=[]; M=[]
    for i in range(0,len(D),n):
        P=D.iloc[i:i+n]; t0=time.time()
        try:
            q=popyt(dl,s,"SELECT id,ra,dec,ndet,mjd,deltamjd,class_star FROM nsc_dr2.object WHERE "+' OR '.join(f"'t'=q3c_radial_query(ra,dec,{x.ra:.5f},{x.de:.5f},{r/3600:.6f})" for x in P.itertuples())); o=blizh(q,P,'ra','dec',r)
            if len(o):
                O.append(o); sohr(O,p+'/nsco.csv'); ids=sorted(set(o.id))
                for k in range(0,len(ids),40):
                    m=popyt(dl,s,"SELECT objectid,exposure,filter,mjd,ra,dec,mag_auto,magerr_auto,mag_aper2,magerr_aper2,fwhm,flags FROM nsc_dr2.meas WHERE objectid IN ("+','.join(f"'{u}'" for u in ids[k:k+40])+")"); M.append(m); sohr(M,p+'/nscm.csv')
            log('nsc',i+len(P),len(D),len(o),sum(map(len,M)),round(time.time()-t0)); time.sleep(1)
        except Exception as e: log('nsc osh',i,repr(e)[:300])
def sdss(D,p,n=25,r=3.5):
    s=ses(); R=[]
    for i in range(0,len(D),n):
        P=D.iloc[i:i+n]; t0=time.time()
        try: q=popyt(dl,s,"SELECT ra,dec,mjd,plate,fiberid,z,zerr,zwarning,class,subclass,survey FROM sdss_dr17.specobj WHERE "+' OR '.join(f"'t'=q3c_radial_query(ra,dec,{x.ra:.5f},{x.de:.5f},{r/3600:.6f})" for x in P.itertuples())); o=blizh(q,P,'ra','dec',r); R.append(o) if len(o) else None; sohr(R,p+'/sdss.csv'); log('sdss',i+len(P),len(D),sum(map(len,R)),round(time.time()-t0)); time.sleep(1)
        except Exception as e: log('sdss osh',i,repr(e)[:300])
def ztf(D,p,r=2.):
    s=ses(); R=[]
    for k,x in enumerate(D.itertuples()):
        try:
            a=s.get('https://api.alerce.online/ztf/v1/objects',params=dict(ra=x.ra,dec=x.de,radius=r,page_size=5),timeout=60)
            for o in a.json().get('items',[]): R.append(pd.DataFrame([{u:o.get(u) for u in ('oid','ndet','firstmjd','lastmjd','g_r_max','class','classifier','probability','meanra','meandec','stellar')}]).assign(nn=x.nn))
        except Exception as e: log('ztf osh',x.nn,repr(e)[:120]); time.sleep(5)
        if k%100==99 or k==len(D)-1: sohr(R,p+'/ztf.csv'); log('ztf',k+1,len(D),len(R))
        time.sleep(.15)
def cadc(D,p,n=10):
    s=ses(); R=[]
    for k,x in enumerate(D.itertuples()):
        q=f"SELECT o.collection,o.instrument_name,p.time_bounds_lower,p.time_exposure,p.energy_bandpassName,p.calibrationLevel,p.dataProductType,o.observationID,p.productID FROM caom2.Plane AS p JOIN caom2.Observation AS o ON p.obsID=o.obsID WHERE CONTAINS(POINT('ICRS',{x.ra:.5f},{x.de:.5f}),p.position_bounds)=1 AND p.time_bounds_lower BETWEEN 54900 AND 57200 AND o.collection IN ('CFHT','CFHTMEGAPIPE','HST','GEMINI','SUBARU','UKIRT','CFHTWIRWOLF')"
        try:
            a=s.get('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),timeout=120)
            if a.status_code==200: t=pd.read_csv(io.StringIO(a.text)); R.append(t.assign(nn=x.nn)) if len(t) else None
            else: log('cadc',x.nn,a.status_code,a.text[:150])
        except Exception as e: log('cadc osh',x.nn,repr(e)[:120]); time.sleep(5)
        if k%50==49 or k==len(D)-1: sohr(R,p+'/cadc.csv'); log('cadc',k+1,len(D),sum(map(len,R)))
        time.sleep(.3)
if __name__=='__main__':
    D=pd.read_csv(sys.argv[1]); p=sys.argv[2]; os.makedirs(p,exist_ok=True); ch=sys.argv[3].split(',') if len(sys.argv)>3 else ['ptf','ptfk','nsc','sdss','ztf','cadc']; T=[]
    T.append(threading.Thread(target=lambda:[globals()[c](D,p) for c in ('ptf','ptfk') if c in ch])); T.append(threading.Thread(target=lambda:[globals()[c](D,p) for c in ('sdss','nsc') if c in ch])); T.append(threading.Thread(target=lambda:[globals()[c](D,p) for c in ('ztf',) if c in ch])); T.append(threading.Thread(target=lambda:[globals()[c](D,p) for c in ('cadc',) if c in ch]))
    [t.start() for t in T]; [t.join() for t in T]; log('KONEC')
