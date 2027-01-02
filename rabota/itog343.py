# N343 itog343.py : itogovaya tablica vspyshek odnoj mashiny: klass, kachestvo, podgonka obrazcami, SIMBAD. python3 itog343.py konv/tab.pkl itog.pkl [povtoryat' kazhdye N minut]
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,time,pickle,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import klass343 as KL, pod343 as PD, imya343 as IM
from scipy.stats import chi2 as C2
ZS=np.linspace(0,3,3001); _e=np.sqrt(.3*(1+ZS)**3+.7); DC=np.r_[0,np.cumsum((1/_e[1:]+1/_e[:-1])/2*(ZS[1]-ZS[0]))]*299792.458/70
def dm(z): z=np.maximum(np.asarray(z,float),1e-4); return 5*np.log10(np.maximum(np.interp(z,ZS,DC)*(1+z),1e-3)*1e5)
NE_SN=['QSO','Seyfert1','Seyfert2','Seyfert','BLLac','AGN','Blazar','AGN_Candidate','QSO_Candidate','Blazar_Candidate']
def prohod(ft,fo,O):
    G=pickle.load(open(fo,'rb')) if os.path.exists(fo) else dict(P={},Z={}); t0=time.time(); S,W=KL.tablica(ft)
    if not len(W): return
    k=(W.vid!='n')&((W.kach.isin(['A','B','G']))|(W.hP<.02)|(W.izv<3)); Q=W[k|(W.vid=='n')&(W.P>.95)]; nz=Q[~Q.id.isin(G['Z'])]
    if len(nz):
        T=IM.simbad(nz.id,nz.ra1,nz.de1); s=IM.svod(T,nz.id)
        for r in s.to_dict('records'): G['Z'][r.pop('id')]=r
    q=W[k&(W.zn>0)]; q=q[[(i not in G['P'] or G['P'][i].get('nk')!=n) for i,n in zip(q.id,q.nk)]]
    for r in q.itertuples():
        z=G['Z'].get(r.id,{}); gz=z.get('g_z',np.nan); kpc=z.get('g_d',99)*np.interp(gz if gz==gz else 0,ZS,DC)/(1+(gz if gz==gz else 0))*1e3/206265; zh=gz if (gz==gz and kpc<45 and z.get('g_tip') not in NE_SN) else None
        try: x=PD.podgon(O,S['R'][r.id],zh) or {}
        except Exception as ex: x=dict(osh=repr(ex)[:80])
        x.pop('G',None); x['zh']=zh if zh else np.nan; x['hkpc']=kpc if zh else np.nan; x['nk']=r.nk; G['P'][r.id]=x
    A=W.merge(pd.DataFrame([dict(id=i,**v) for i,v in G['Z'].items()],columns=['id','s_im','s_tip','s_d','g_im','g_tip','g_z','g_d']),on='id',how='left').merge(pd.DataFrame([dict(id=i,**{a:b for a,b in v.items() if a!='nk'}) for i,v in G['P'].items()]),on='id',how='left')
    if 'cs' in A: A['c_luch']=A[['cs','ck']].min(axis=1); A['lnp']=C2.logsf(A.c_luch,np.maximum(A.ntoch-3,1))/np.log(10); A['lnpsn']=C2.logsf(A.csn,np.maximum(A.ntoch-3,1))/np.log(10)
    A['Mh']=np.where(A.zh>0,A.mmax-dm(A.zh.fillna(1)),np.nan); G['A']=A; G['nkus']=len(S['kus']); pickle.dump(G,open(fo+'.ch','wb')); os.replace(fo+'.ch',fo); b=A[A.kach.isin(['A','B'])&~A.kl.isin(['kvazar?','zvezda','zvezda?','propala'])&~A.s_tip.isin(NE_SN)]; print(time.strftime('%H:%M:%S',time.gmtime()),'kuskov',G['nkus'],'vsego',len(A),'novyh podgonok',len(q),'| A,B ne zvezda i ne yadro-kvazar:',len(b),'iz nih izvestny',int(((b.kl=='izv')|b.s_tip.fillna('').str.contains('Supernova|Catac')).sum()),'| s',round(time.time()-t0),flush=True)
if __name__=='__main__':
    O=PD.Obr()
    while True:
        try: prohod(sys.argv[1],sys.argv[2],O)
        except Exception as e: import traceback; print('OSHIBKA',traceback.format_exc()[-500:],flush=True)
        if len(sys.argv)<4: break
        time.sleep(60*float(sys.argv[3]))
