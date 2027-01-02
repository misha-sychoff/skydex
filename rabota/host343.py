
# N343 host343.py : hozyaeva vspyshek po Legacy Surveys DR10 (Data Lab). python3 host343.py <vhod.csv id,ra,de,mmax> <vyhod.csv>
import io,sys,time,requests,numpy as np,pandas as pd
SD=requests.Session(); SD.headers['User-Agent']='python-requests (citizen astronomy research)'
def dl(q,t=300,n=3):
    e=''
    for k in range(n):
        try:
            r=SD.post('https://datalab.noirlab.edu/tap/sync',data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q),timeout=t)
            if r.status_code==200 and not r.text.startswith('<?xml'): return pd.read_csv(io.StringIO(r.text))
            e=r.text[:600]
        except Exception as ex: e=repr(ex)[:200]
        time.sleep(8+10*k)
    raise IOError(e[-300:])
def sigma(m): return 10**(.33*(np.asarray(m,float)-24)-2.44)/(.33*np.log(10))
ZS=np.linspace(0,3,3001); _e=np.sqrt(.3*(1+ZS)**3+.7); DC=np.r_[0,np.cumsum((1/_e[1:]+1/_e[:-1])/2*(ZS[1]-ZS[0]))]*299792.458/70
def dm(z): z=np.asarray(z,float); return 5*np.log10(np.maximum(np.interp(z,ZS,DC)*(1+z),1e-3)*1e5)
def partiya(D,tab):
    w=' OR '.join(f"'t'=q3c_radial_query(ra,dec,{x:.6f},{y:.6f},{22/3600:.6f})" for x,y in zip(D.ra,D.de)); q=dl(f"SELECT ls_id,ra,dec,type,mag_g,mag_r,mag_z,shape_r FROM {tab}.tractor WHERE ({w})"); O=[]; H=[]
    for r in D.itertuples():
        d=np.hypot((q.ra-r.ra)*np.cos(np.radians(r.de)),q.dec-r.de)*3600; t=q[d<22].assign(d=d[d<22]); z=dict(id=r.id,ra=r.ra,de=r.de,mmax=r.mmax,nl=len(t))
        if len(t):
            m=np.where(t.mag_r>0,t.mag_r,t.mag_z); gal=(t.type!='PSF').to_numpy(); rr=np.maximum(t.shape_r.fillna(0).to_numpy(),.3); P=1-np.exp(-np.pi*np.maximum(t.d.to_numpy(),np.where(gal,rr,.3))**2*sigma(np.maximum(np.nan_to_num(m,nan=26.),12))); P=np.where(gal&(np.nan_to_num(m,nan=30.)<24.6),P,1.); c=t.iloc[int(np.argmin(t.d.to_numpy()))]; j=int(np.argmin(P))
            if c.d<.8: z.update(tR=c.mag_r,tG=c.mag_g,tZ=c.mag_z,tTip=c.type,tD=c.d)
            if P[j]<1: a=t.iloc[j]; z.update(ls=int(a.ls_id),lr=a.mag_r,lg=a.mag_g,lzm=a.mag_z,ltip=a.type,ld=a.d,lrad=a.shape_r,lP=P[j]); H.append(int(a.ls_id))
        O.append(z)
    O=pd.DataFrame(O)
    if H: p=dl(f"SELECT ls_id,z_phot_median,z_phot_l68,z_phot_u68,z_spec FROM {tab}.photo_z WHERE ls_id IN ({','.join(map(str,set(H)))})"); p=p.rename(columns=dict(ls_id='ls',z_phot_median='lz',z_phot_l68='lzl',z_phot_u68='lzu',z_spec='lzs')); O=O.merge(p,on='ls',how='left')
    return O
def dopisat(O):
    zs=O.get('lzs',pd.Series(np.nan,O.index)).astype(float); zp=O.get('lz',pd.Series(np.nan,O.index)).astype(float); zz=np.where(zs>0,zs,np.where(zp>0,zp,np.nan)); O['zz']=zz; O['Mabs']=np.where(zz>0,O.mmax-dm(np.maximum(np.nan_to_num(zz,nan=1),1e-3)),np.nan); O['kpc']=O.get('ld',np.nan)*np.interp(np.nan_to_num(zz),ZS,DC)/(1+np.nan_to_num(zz))*1e3/206265; return O
if __name__=='__main__':
    D=pd.read_csv(sys.argv[1]); R=[]; t0=time.time(); f=sys.argv[2]
    try: R=[pd.read_csv(f)]; D=D[~D.id.isin(R[0].id)]
    except Exception: pass
    for s in range(0,len(D),20):
        for tab in ('ls_dr10','ls_dr9'):
            try: q=partiya(D.iloc[s:s+20],tab); 
            except Exception as e: print('DL',tab,repr(e)[-200:],flush=True); q=None
            if q is not None and (q.nl>0).mean()>.3: break
        if q is not None: R.append(q); dopisat(pd.concat(R,ignore_index=True)).to_csv(f,index=False)
        print(min(s+20,len(D)),len(D),round(time.time()-t0),'s',flush=True)
    print('KONEC',flush=True)
