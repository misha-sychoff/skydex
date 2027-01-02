# №350: какие снимки DECam накрыли места вспышек в нужные дни. python3 pokr350.py <mesta.csv: nn,ra,de,t0,t1,F0> <папка>
# каталог NSC DR2 (NOIRLab Data Lab, TAP): выдержки и углы кристаллов; на выходе nakryto.csv (все пары) и zad_decam.csv (самый глубокий снимок в каждом цвете внутри окна)
import requests,io,sys,time,os,numpy as np,pandas as pd
P=pd.read_csv(sys.argv[1]); O=sys.argv[2]; os.makedirs(O,exist_ok=True); H={'User-Agent':'python-requests (citizen astronomy research)'}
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
f=O+'/exp.csv'; d0,d1=P.de.min()-1.3,P.de.max()+1.3
if not os.path.exists(f):
    E=[]; B=sorted({int(x//10) for x in np.r_[P.ra-1.5,P.ra,P.ra+1.5]%360})
    for b in B:
        e=tap(f"SELECT exposure,instrument,ra,dec,mjd,filter,exptime,fwhm,depth95 FROM nsc_dr2.exposure WHERE ra>={b*10} AND ra<{b*10+10} AND dec BETWEEN {d0:.2f} AND {d1:.2f} AND mjd<57100"); print(b*10,None if e is None else len(e),flush=True)
        if e is not None: E.append(e)
    pd.concat(E).to_csv(f,index=False)
E=pd.read_csv(f); E=E[E.instrument=='c4d'].reset_index(drop=True); ra,de,t0,t1=[P[c].values for c in ('ra','de','t0','t1')]; s=[]
for i,e in enumerate(E.itertuples()):
    d=np.hypot(((ra-e.ra+180)%360-180)*np.cos(np.radians(e.dec)),de-e.dec); k=np.where((d<1.15)&(e.mjd>=t0-15)&(e.mjd<=t1+30))[0]; s+=[(i,j) for j in k]
s=np.array(s).reshape(-1,2); nuzh=list(E.exposure.values[np.unique(s[:,0])]); print('par',len(s),'vyderzhek',len(nuzh),flush=True); g=O+'/chip.csv'; C=[pd.read_csv(g)] if os.path.exists(g) else []; est=set(C[0].exposure) if C else set(); nuzh=[x for x in nuzh if x not in est]
for i in range(0,len(nuzh),40):
    q=','.join("'%s'"%x for x in nuzh[i:i+40]); c=tap(f"SELECT exposure,ccdnum,ra,dec,vertex_ra1,vertex_dec1,vertex_ra2,vertex_dec2,vertex_ra3,vertex_dec3,vertex_ra4,vertex_dec4,depth95 FROM nsc_dr2.chip WHERE exposure IN ({q})")
    if c is None: print('net',i,flush=True); continue
    C.append(c)
    if i%400==0 or i+40>=len(nuzh): pd.concat(C).to_csv(g,index=False); print(time.strftime('%H:%M:%S'),i,len(nuzh),sum(map(len,C)),flush=True)
C=pd.concat(C); ci={k:x for k,x in C.groupby('exposure')}
def vnutri(x,y,vx,vy):
    w=False; n=len(vx)
    for a in range(n):
        b=(a+1)%n
        if (vy[a]>y)!=(vy[b]>y) and x<(vx[b]-vx[a])*(y-vy[a])/(vy[b]-vy[a])+vx[a]: w=not w
    return w
R=[]
for i,j in s:
    c=ci.get(E.exposure[i]); 
    if c is None: continue
    x,y=ra[j],de[j]; u=c[(abs(c.ra-x)*np.cos(np.radians(y))<.25)&(abs(c.dec-y)<.16)]
    for v in u.itertuples():
        vx=np.array([v.vertex_ra1,v.vertex_ra2,v.vertex_ra3,v.vertex_ra4]); vy=np.array([v.vertex_dec1,v.vertex_dec2,v.vertex_dec3,v.vertex_dec4]); o=np.argsort(np.arctan2(vy-vy.mean(),vx-vx.mean()))
        if vnutri(x,y,vx[o],vy[o]): R.append((int(P.nn[j]),x,y,E.exposure[i],int(v.ccdnum),E.mjd[i],E['filter'][i],P.F0[j],float(v.depth95),E.exptime[i],int(t0[j]-.5<=E.mjd[i]<=t1[j]+.5))); break
K=pd.DataFrame(R,columns=['nn','ra','de','exposure','ccd','mjd','f','F0','d95','exptime','vn']); K.to_csv(O+'/nakryto.csv',index=False); K=K[K.exposure.str.startswith('c4d_')]
# внутри окна самый глубокий снимок в каждом цвете; если внутри окна ничего нет, самый глубокий в пределах -15..+30 суток
V=K[K.vn==1]; V=pd.concat([V,K[~K.nn.isin(V.nn)]]); Z=V.sort_values('d95',ascending=False).groupby(['nn','f']).head(1); gr=set(Z[Z.f.isin(list('griz'))].nn); Z=Z[Z.f.isin(list('griz')+['Y'])|(~Z.nn.isin(gr)&(Z.f=='VR'))].sort_values(['nn','f']); Z.to_csv(O+'/zad_decam.csv',index=False); print('nakryto mest',K.nn.nunique(),'zadanij',len(Z),'KONEC',flush=True)
