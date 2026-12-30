# Spisok fajlov Breakthrough Listen -> polnye seansy "zvezda, mimo" x3 i rasstoyaniya po SIMBAD
import re,time,hashlib,json,requests,pandas as pd
UA={'User-Agent':'python-requests (citizen astronomy research)'}
def spisok_bl(fn='/content/bl/spisok.csv'):
    L=pd.read_csv(fn,header=None,names=['utc','mjd','proj','target','ra','dec','freq','type','size','md5','url']); L['prod']=L.url.str.extract(r'\.(0000|0001|0002)\.')[0]; L['fn']=L.url.str.split('/').str[-1]; L['ses']=L.url.str.extract(r'/((?:AGBT|TGBT|P)[^/]+)/')[0]; e=L.fn.str.extract(r'^(.*?)_?(?:\d+bit_)?guppi_(\d{5})_(\d+)_(.*?)_(\d{4})\.'); L[['uzly','d','s','cel','nom']]=e; return L
def kadensy(L,prod='0002'):
    M=L[(L['prod']==prod)].copy(); M['k']=pd.to_numeric(M.nom); M['sec']=pd.to_numeric(M.s); M['dd']=pd.to_numeric(M.d); M=M.drop_duplicates(['ses','dd','sec','cel','k','uzly']).sort_values(['ses','uzly','dd','sec','k']); O=[]
    for (ses_,uz),g in M.groupby(['ses','uzly']):
        g=g.reset_index(drop=True); i=0; n=len(g)
        while i<=n-6:
            w=g.iloc[i:i+6]; A=w.cel.iloc[0]
            ok=(w.cel.iloc[2]==A)&(w.cel.iloc[4]==A)&(w.cel.iloc[1]!=A)&(w.cel.iloc[3]!=A)&(w.cel.iloc[5]!=A)&(w.k.iloc[5]-w.k.iloc[0]==5)&((w.dd.iloc[5]-w.dd.iloc[0])*86400+w.sec.iloc[5]-w.sec.iloc[0]<4000)
            if ok: O.append(dict(ses=ses_,uzly=uz,d=int(w.dd.iloc[0]),s=int(w.sec.iloc[0]),k=int(w.k.iloc[0]),cel=A,ra=float(w.ra.iloc[0]),dec=float(w.dec.iloc[0]),off=[x for x in w.cel.iloc[[1,3,5]]],f1=float(w.freq.iloc[0]),url=list(w.url),size=int(w['size'].sum()))); i+=6
            else: i+=1
    return pd.DataFrame(O)
def seansy(fn='/content/bl/spisok.csv',prod='0002'):
    C=kadensy(spisok_bl(fn),prod); C['h']=C.url.map(lambda u:hashlib.md5(u[0].encode()).hexdigest()); C=C.sort_values('h').reset_index(drop=True); C['id']=C.h.map(lambda x:int(x[:7],16)%10**8); assert C.id.is_unique; C['dol']=C.h.map(lambda x:int(x[8:12],16)%2); return C
def imya(n):
    m=re.match(r'^hip\s*0*(\d+)',n,re.I)
    if m: return 'HIP %s'%m.group(1)
    m=re.match(r'^(gj|gl)[_ ]?0*(\d+\.?\d*)([a-d]*)$',n,re.I)
    if m: return ('GJ %s %s'%(m.group(2),m.group(3).upper())).strip()
    m=re.match(r'^hd[_ ]?(\d+)',n,re.I)
    if m: return 'HD %s'%m.group(1)
    return 'LHS 292' if n=='LHS292' else None
def rasst(C):
    # dobavlyaet main, plx, pc po SIMBAD
    C=C.copy(); C['im']=C.cel.map(imya); nm=sorted(set(C.im.dropna())); PL={}
    for k in range(0,len(nm),250):
        s="SELECT i.id,b.main_id,b.plx_value,b.sp_type,b.ra,b.dec FROM ident AS i JOIN basic AS b ON i.oidref=b.oid WHERE i.id IN (%s)"%','.join("'%s'"%n for n in nm[k:k+250])
        for B in ('https://simbad.idia.ac.za/simbad/sim-tap/sync','https://simbad.cds.unistra.fr/simbad/sim-tap/sync'):
            try:
                r=requests.post(B,data=dict(request='doQuery',lang='adql',format='json',query=s,maxrec=5000),headers=UA,timeout=90)
                if r.status_code==200:
                    for d in r.json()['data']: PL[re.sub(r'\s+',' ',d[0]).strip()]=d[1:]
                    break
            except Exception as e: print(B,repr(e)[:80])
        time.sleep(1)
    C['plx']=C.im.map(lambda n:(PL.get(n) or [None,None])[1]).astype(float); C['main']=C.im.map(lambda n:(PL.get(n) or [None])[0]); C['pc']=1000/C.plx.where(C.plx>0); return C
