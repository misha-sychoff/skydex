
# N343 imya343.py : chto uzhe izvestno v meste vspyshki: SIMBAD (zerkalo IDIA, skripty) i Milliquas. import imya343 as IM; T=IM.simbad(id,ra,de)
import requests,time,re,numpy as np,pandas as pd
S=requests.Session(); S.headers['User-Agent']='python-requests (citizen astronomy research)'; U='https://simbad.idia.ac.za/simbad/sim-script'
def simbad(ids,ra,de,r=30.,n=60,pauza=.7):
    """vse ob'ekty SIMBAD v r sekundah: id, imya, tip, ra, de, z, V, G, d (sek)"""
    O=[]; ids=list(ids); ra=np.asarray(ra,float); de=np.asarray(de,float)
    for s in range(0,len(ids),n):
        q=['output console=off script=off','format object "%IDLIST(1)|%OTYPE(S)|%COO(d;A D;ICRS;J2000;2000)|%RV(Z)|%FLUXLIST(V)[%*(F)]|%FLUXLIST(G)[%*(F)]"']
        for k in range(s,min(s+n,len(ids))): q+=[f'echodata @@{k}',f'query coo {ra[k]:.6f} {de[k]:+.6f} radius={r:.0f}s frame=ICRS']
        for p in range(4):
            try: t=S.post(U,data={'script':'\n'.join(q)+'\n'},timeout=120); t.raise_for_status(); t=t.text; break
            except Exception as e: t=''; print('SIMBAD',s,repr(e)[:120],flush=True); time.sleep(8)
        k=None
        for l in t.split('\n'):
            m=re.match(r'@@(\d+)',l.strip())
            if m: k=int(m[1]); continue
            a=l.split('|')
            if k is None or len(a)<6: continue
            try: x,y=[float(v) for v in a[2].split()[:2]]
            except Exception: continue
            f=lambda v: float(v) if re.fullmatch(r'\s*[-+]?\d+\.?\d*(e-?\d+)?\s*',v,re.I) else np.nan
            O.append((ids[k],a[0].strip(),a[1].strip(),x,y,f(a[3]),f(a[4]),f(a[5]),float(np.hypot((x-ra[k])*np.cos(np.radians(de[k])),y-de[k])*3600)))
        time.sleep(pauza)
    return pd.DataFrame(O,columns=['id','imya','tip','sra','sde','sz','sV','sG','sd'])
def svod(T,ids):
    """blizhajshij v 3 sek i luchshaya galaktika s z"""
    R=[]
    for i,g in T.groupby('id'):
        a=g[g.sd<3].sort_values('sd'); b=g[g.sz.notna()&(g.sz>.0005)&~g.tip.isin(['Star','PM*','WD*'])].sort_values('sd'); R.append(dict(id=i,s_im=a.imya.iloc[0] if len(a) else '',s_tip=a.tip.iloc[0] if len(a) else '',s_d=a.sd.iloc[0] if len(a) else np.nan,g_im=b.imya.iloc[0] if len(b) else '',g_tip=b.tip.iloc[0] if len(b) else '',g_z=b.sz.iloc[0] if len(b) else np.nan,g_d=b.sd.iloc[0] if len(b) else np.nan))
    return pd.DataFrame(R,columns=['id','s_im','s_tip','s_d','g_im','g_tip','g_z','g_d']).set_index('id').reindex(ids).reset_index()
