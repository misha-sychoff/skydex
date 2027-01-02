# N343 kat343.py : katalogi ryadom s kandidatom (Gaia DR3 i ob'ekty slozhennyh snimkov PS1) iz otkrytyh HATS na AWS; razdely kladutsya na disk i ispol'zuyutsya povtorno
import os,io,time,threading,numpy as np,pandas as pd,requests,healpy as hp,pyarrow.parquet as pq,pyarrow.fs as pafs
from scipy.spatial import cKDTree
B='https://stpubdata.s3.us-east-1.amazonaws.com/'
OPIS=dict(gaia=('gaia/gaia_dr3/public/hats/gaia',['ra','dec','phot_g_mean_mag','parallax','parallax_error','pmra','pmdec','pmra_error','pmdec_error','bp_rp','in_qso_candidates']),
          ps=('panstarrs/ps1/public/hats/stack_object/stack_object',['raStack','decStack','primaryDetection','gPSFMag','gKronMag','rPSFMag','rKronMag','iPSFMag','iKronMag','zPSFMag','zKronMag','rKronRad','iKronRad']))
def xyz(r,d): r,d=np.radians(np.asarray(r,float)),np.radians(np.asarray(d,float)); return np.stack([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)],-1)
class Kat:
    def __init__(s,imya,kesh,skolko=4):
        s.im,(s.p,s.kol)=imya,OPIS[imya]; s.q=pd.read_csv(io.StringIO(requests.get(B+s.p+'/partition_info.csv',timeout=60).text)); s.set={(int(a),int(b)) for a,b in zip(s.q.Norder,s.q.Npix)}; s.nor=sorted(set(s.q.Norder)); s.k=kesh; os.makedirs(kesh,exist_ok=True); s.pam={}; s.sk=skolko; s.fs=pafs.S3FileSystem(anonymous=True,region='us-east-1')
    def razdely(s,ra,de,r):
        """vse razdely, kotorye zadevaet krug r sekund vokrug kazhdoj tochki"""
        o=[set() for _ in ra]; v=xyz(ra,de); rr=np.radians(r/3600)
        for n in s.nor:
            for i in range(len(ra)):
                for p in hp.query_disc(2**int(n),v[i],rr*1.02,inclusive=True,nest=True,fact=16):
                    if (int(n),int(p)) in s.set: o[i].add((int(n),int(p)))
        return o
    def razdel(s,k):
        if k in s.pam: return s.pam[k]
        f=f'{s.k}/{s.im}_{k[0]}_{k[1]}.npz'
        if os.path.exists(f):
            try: z=np.load(f); D={c:z[c] for c in z.files}
            except Exception: D=None
        else: D=None
        if D is None:
            for a in range(4):
                try: t=pq.ParquetFile(s.fs.open_input_file(f'stpubdata/{s.p}/dataset/Norder={k[0]}/Dir={k[1]//10000*10000}/Npix={k[1]}.parquet')).read(columns=s.kol).to_pandas(); break
                except Exception as e:
                    if a==3: raise
                    time.sleep(2+3*a)
            D={c:np.nan_to_num(pd.to_numeric(t[c],errors='coerce').to_numpy(np.float64 if c.lower().startswith(('ra','dec')) and len(c)<9 else np.float32),nan=-999.) for c in s.kol}
            if s.im=='ps': j=(D['primaryDetection']>0)&((D['rKronMag']>0)|(D['iKronMag']>0)|(D['gKronMag']>0)|(D['zKronMag']>0)); D={c:v[j] for c,v in D.items()}
            np.savez(f+'.ch.npz',**D); os.replace(f+'.ch.npz',f)
        a,b=s.kol[:2]; D['_t']=cKDTree(xyz(D[a],D[b])); 
        while len(s.pam)>=s.sk: s.pam.pop(next(iter(s.pam)))
        s.pam[k]=D; return D
    def vokrug(s,ra,de,r):
        """spisok tablic: sosedi kazhdoj tochki v radiuse r sekund, kolonka d - rasstoyanie"""
        ra,de=np.atleast_1d(np.asarray(ra,float)),np.atleast_1d(np.asarray(de,float)); R=s.razdely(ra,de,r); v=xyz(ra,de); O=[[] for _ in ra]
        for k in sorted(set().union(*R)) if len(ra) else []:
            D=s.razdel(k)
            for i in range(len(ra)):
                if k not in R[i]: continue
                j=D['_t'].query_ball_point(v[i],r/206265)
                if j: d=np.linalg.norm(D['_t'].data[j]-v[i],axis=1)*206265; O[i].append(pd.DataFrame({**{c:D[c][j] for c in s.kol},'d':d}))
        return [pd.concat(o,ignore_index=True).sort_values('d') if o else None for o in O]
def sigma(m): return 10**(.33*(np.asarray(m,float)-24)-2.44)/(.33*np.log(10))
def hozyain(t,F_mag,svoj):
    """samaya veroyatnaya galaktika: naimen'shij shans sluchajnoj blizosti (Bloom 2002). svoj - na meste vspyshki v ostal'noe vremya nichego net, znachit ob'ekt blizhe 0.7" na slozhennom snimke i est' sama vspyshka"""
    o=dict(hP=1.,hd=np.nan,hm=np.nan,hr=np.nan,hgal=0,hra=np.nan,hde=np.nan,hgr=np.nan)
    if t is None or not len(t): return o
    m=np.where(t.rKronMag>0,t.rKronMag,np.where(t.iKronMag>0,t.iKronMag+.3,np.where(t.gKronMag>0,t.gKronMag-.5,np.where(t.zKronMag>0,t.zKronMag+.5,99.)))); rk=np.where(t.rKronRad>0,t.rKronRad,np.where(t.iKronRad>0,t.iKronRad,2.)); e=np.stack([np.where((t[a+'PSFMag']>0)&(t[a+'KronMag']>0),t[a+'PSFMag']-t[a+'KronMag'],np.nan) for a in 'gri'],1)
    with np.errstate(all='ignore'): ext=np.nanmean(e,1)
    ok=(m<23.3)
    if svoj: ok&=(t.d.to_numpy()>.7)
    gal=ext>.07; d=np.maximum(t.d.to_numpy(),np.where(gal,.5*np.minimum(rk,40),.3)); P=1-np.exp(-np.pi*d**2*sigma(np.maximum(m,12))); P=np.where(ok&gal,P,1.)
    if not ok.any() or P.min()>=1: return o
    j=int(np.argmin(P)); g,r=t.gKronMag.iloc[j],t.rKronMag.iloc[j]; return dict(hP=float(P[j]),hd=float(t.d.iloc[j]),hm=float(m[j]),hr=float(rk[j]),hgal=1,hra=float(t.raStack.iloc[j]),hde=float(t.decStack.iloc[j]),hgr=float(g-r) if g>0 and r>0 else np.nan)
def pod(tg,tp):
    """chto lezhit tochno na meste: zvezda Gaia (do 1.2"), ob'ekt PS1 (do 0.8")"""
    o=dict(gd=np.nan,gg=np.nan,gplx=0.,gpm=0.,gpms=0.,gbr=np.nan,gq=0,pd=np.nan,pr=np.nan,pext=np.nan)
    if tg is not None and len(tg):
        r=tg.iloc[0]
        if r.d<1.5: o.update(gd=float(r.d),gg=float(r.phot_g_mean_mag),gplx=float(r.parallax/r.parallax_error) if r.parallax_error>0 else 0.,gpm=float(np.hypot(r.pmra,r.pmdec)) if r.pmra>-900 else 0.,gpms=float(np.hypot(r.pmra/max(r.pmra_error,1e-3),r.pmdec/max(r.pmdec_error,1e-3))) if r.pmra>-900 and r.pmra_error>0 else 0.,gbr=float(r.bp_rp),gq=int(r.in_qso_candidates>0))
        b=tg[(tg.pmra>-900)]; pm=np.hypot(b.pmra,b.pmdec)/1000; j=(pm>.1)&(b.d<pm*9+1.5); o['pmb']=int(j.any()); y=tg[(tg.phot_g_mean_mag>0)&(tg.d<30)]; o['yark']=float((y.phot_g_mean_mag+2.5*np.log10(np.maximum(y.d,1.))).min()) if len(y) else 99.
    if tp is not None and len(tp):
        r=tp.iloc[0]
        if r.d<1.: e=[r[a+'PSFMag']-r[a+'KronMag'] for a in 'gri' if r[a+'PSFMag']>0 and r[a+'KronMag']>0]; o.update(pd=float(r.d),pr=float(r.rKronMag if r.rKronMag>0 else r.iKronMag),pext=float(np.mean(e)) if e else np.nan)
    return o
