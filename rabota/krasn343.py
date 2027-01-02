# N343 krasn343.py : krasnye smeshcheniya galaktik u vspyshek: DESI DR1 i SDSS DR17 (Data Lab), foto-z Duncan 2022 (VizieR VII/292, zerkalo IDIA). python3 krasn343.py itog.pkl krasn [povtor, minut] : dopisyvaet novye mesta
import sys,io,time,requests,numpy as np,pandas as pd
S=requests.Session(); S.headers['User-Agent']='python-requests (citizen astronomy research)'
def dl(q,t=300,n=5):
    e=''
    for k in range(n):
        try:
            r=S.post('https://datalab.noirlab.edu/tap/sync',data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),timeout=t)
            if r.status_code==200 and not r.text.startswith('<?xml'): return pd.read_csv(io.StringIO(r.text))
            e=r.text[-250:]
        except Exception as ex: e=repr(ex)[:200]
        time.sleep(15+25*k)
    raise IOError(e)
def raz(q,D,r,a='ra',d='dec'):
    O=[]
    for x in D.itertuples():
        s=np.hypot((q[a]-x.ra)*np.cos(np.radians(x.de)),q[d]-x.de)*3600; j=s<r
        if j.any(): O.append(q[j].assign(id=x.id,d=s[j]))
    return pd.concat(O) if O else pd.DataFrame()
def spektry(D,f,r=12.,n=25):
    R=[]
    for s in range(0,len(D),n):
        P=D.iloc[s:s+n]
        for tab,kol,a,d in (('desi_dr1.zpix','mean_fiber_ra,mean_fiber_dec,z,zerr,zwarn,spectype,zcat_primary','mean_fiber_ra','mean_fiber_dec'),('sdss_dr17.specobj','ra,dec,z,zerr,zwarning,class,subclass','ra','dec')):
            w=' OR '.join(f"'t'=q3c_radial_query({a},{d},{x:.5f},{y:.5f},{r/3600:.6f})" for x,y in zip(P.ra,P.de))
            try: q=dl(f"SELECT {kol} FROM {tab} WHERE ({w})"); o=raz(q,P,r,a,d); 
            except Exception as e: print('DL',tab,s,repr(e)[-160:],flush=True); continue
            if len(o): R.append(o.rename(columns={a:'zra',d:'zde','class':'spectype','zwarning':'zwarn'}).assign(kat=tab.split('.')[0]))
        if R: pd.concat(R).to_csv(f+'_sp.csv',index=False)
        print(time.strftime('%H:%M:%S',time.gmtime()),'spektry',s+len(P),len(D),sum(map(len,R)),flush=True); time.sleep(3)
def foto(D,f,r=8.):
    R=[]
    for k,x in enumerate(D.itertuples()):
        for z in ('south','north') if x.de<33 else ('north','south'):
            try: t=S.get('https://vizier.idia.ac.za/viz-bin/asu-tsv',params=[('-source','VII/292/'+z),('-c',f'{x.ra:.5f} {x.de:+.5f}'),('-c.rs',str(r)),('-out.add','_r'),('-out.all','1'),('-oc.form','D.')],timeout=70).text
            except Exception as e: print('VZ',x.id,repr(e)[:80],flush=True); continue
            L=[l.split('\t') for l in t.split('\n') if l and not l.startswith('#')]
            if len(L)>3: h=[c.strip() for c in L[0]]; R+=[dict(zip(h,[v.strip() for v in l]),id_=x.id) for l in L[3:] if len(l)==len(h)]; break
        if k%20==19 or k==len(D)-1: pd.DataFrame(R).to_csv(f+'_foto.csv',index=False); print(time.strftime('%H:%M:%S',time.gmtime()),'foto',k+1,len(D),len(R),flush=True)
        time.sleep(.5)
def novye(fi,f):
    import pickle,os
    A=pickle.load(open(fi,'rb'))['A']; NE=['QSO','Seyfert1','Seyfert2','Seyfert','BLLac','AGN','Blazar','AGN_Candidate','QSO_Candidate','Blazar_Candidate']; b=A[A.kach.isin(['A','B'])&(A.vid!='n')&(A.zn>0)&~A.kl.isin(['kvazar?','zvezda','zvezda?'])&~A.s_tip.isin(NE)]; D=pd.DataFrame(dict(id=b.id,ra=b.ra1,de=b.de1)); g=f+'_done.txt'; d=set(open(g).read().split()) if os.path.exists(g) else set(); return D[~D.id.isin(d)].reset_index(drop=True)
if __name__=='__main__':
    import threading,os
    fi,f=sys.argv[1:3]; k=0
    while True:
        D=novye(fi,f)
        if len(D):
            k=int(time.time()); a=threading.Thread(target=spektry,args=(D,f'{f}_{k}')); b=threading.Thread(target=foto,args=(D,f'{f}_{k}')); a.start(); b.start(); a.join(); b.join(); open(f+'_done.txt','a').write('\n'.join(D.id)+'\n')
        print('KONEC',len(D),flush=True)
        if len(sys.argv)<4: break
        time.sleep(60*float(sys.argv[3]))
