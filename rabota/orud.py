# orud.py : obshchie orudiya dlya proverki mesta na nebe (VizieR IDIA, SIMBAD IDIA, hips2fits, Legacy Survey, Data Lab, IRSA)
import requests,io,time,json,base64,re,numpy as np,concurrent.futures as cf
H={'User-Agent':'python-requests (citizen astronomy research)'}
def viz2(cat,ra,de,rs,out='**',extra=None,t=40):
    """konus v kataloge VizieR (zerkalo IDIA) -> spisok slovarej"""
    P=[('-source',cat),('-c',f'{ra:.6f} {de:+.6f}'),('-c.eq','J2000'),('-c.rs',str(rs)),('-out.max','200')]
    P+=[('-out',o) for o in ([out] if isinstance(out,str) else out)]+list((extra or {}).items()); er=''
    for k in range(3):
        try:
            r=requests.get('https://vizier.idia.ac.za/viz-bin/asu-tsv',params=P,headers=H,timeout=t); L=[x for x in r.text.split('\n') if x and not x.startswith('#')]; L=[x.split('\t') for x in L]
            if len(L)<4: return []
            h=[a.strip() for a in L[0]]; return [dict(zip(h,[b.strip() for b in x])) for x in L[3:] if len(x)==len(h)]
        except Exception as e: er=repr(e)[:90]; time.sleep(2+3*k)
    return [{'err':er}]
def simb(ra,de,r=6,t=40):
    s=f'output console=off script=off\nformat object "%IDLIST(1)|%OTYPE(S)|%RV(V Z)|%COO(d;A D)|%FLUXLIST(V,R,G;N=F,)|%DIST"\nquery coo {ra:.6f} {de:+.6f} radius={r}s\n'
    for k in range(3):
        try: x=requests.post('https://simbad.idia.ac.za/simbad/sim-script',data={'script':s},headers=H,timeout=t).text; return [l.strip() for l in x.split('\n') if '|' in l]
        except Exception as e: er=repr(e)[:90]; time.sleep(2+3*k)
    return [er]
def hips(h,ra,de,f=40,n=300,fmt='jpg',t=60):
    from PIL import Image
    for k in range(3):
        try:
            r=requests.get('https://alasky.cds.unistra.fr/hips-image-services/hips2fits',params=dict(hips=h,ra=ra,dec=de,fov=f/3600,width=n,height=n,projection='TAN',format=fmt),headers=H,timeout=t)
            if r.status_code==200: return Image.open(io.BytesIO(r.content)).convert('RGB') if fmt=='jpg' else r.content
            er=str(r.status_code)
        except Exception as e: er=repr(e)[:80]
        time.sleep(2+3*k)
    return er
def leg(ra,de,n=152,px=.262,lay='ls-dr10',t=90):
    from PIL import Image
    for k in range(3):
        try:
            r=requests.get('https://www.legacysurvey.org/viewer/jpeg-cutout',params=dict(ra=f'{ra:.6f}',dec=f'{de:.6f}',layer=lay,pixscale=px,size=n),headers=H,timeout=t)
            if r.status_code==200: return Image.open(io.BytesIO(r.content)).convert('RGB')
            er=str(r.status_code)
        except Exception as e: er=repr(e)[:80]
        time.sleep(3)
    return er
def dl(q,t=60):
    r=requests.post('https://datalab.noirlab.edu/tap/sync',data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),headers=H,timeout=t); return r.text
def irsa(q,t=100):
    r=requests.post('https://irsa.ipac.caltech.edu/TAP/sync',data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),headers=H,timeout=t); return r.text
def b85(b): print('B85:'+base64.b85encode(b).decode())
def parall(f,L,n=6,t=150):
    """f(x) dlya kazhdogo x v potokah; ne dol'she t sekund v summe"""
    ex=cf.ThreadPoolExecutor(n); F={ex.submit(f,x):i for i,x in enumerate(L)}; O=[None]*len(L); t0=time.time()
    try:
        for a in cf.as_completed(F,timeout=t):
            try: O[F[a]]=a.result()
            except Exception as e: O[F[a]]=repr(e)[:100]
    except Exception as e: pass
    ex.shutdown(wait=False,cancel_futures=True); return O
