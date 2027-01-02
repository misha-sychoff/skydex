# N343 astn343.py : spisok vseh izvestnyh asteroidov, pochti stoyavshih na meste, po nocham 2009-2015; i bystraya sverka vspyshek s nim
# python3 astn343.py <papka> <potokov>   : skachat' elementy (JPL SBDB), prointegrirovat' nazad, zapisat' ast_noch.npy
import os,sys,time,json,ctypes as C,numpy as np
T_=os.path.dirname(os.path.abspath(__file__)); AU=149597870.7; UA={'User-Agent':'python-requests (citizen astronomy research)'}
GM=np.array([2.95912208284119561e-4,4.91250019488931818e-11,7.24345233264411869e-10,8.88769244670710e-10,1.09318946240243e-11,9.54954882972581189e-11,2.82534582522579175e-7,8.45970599337629027e-8,1.29202656496823994e-8,1.52435734788519386e-8,2.17509646489335811e-12,1.3964518123081070e-13,3.0471146330043200e-14,3.8548000225257904e-14])
STR=np.dtype([('n','<i4'),('id','<i4'),('ra','<i4'),('de','<i4'),('vra','<f4'),('vde','<f4'),('ara','<f4'),('ade','<f4'),('dist','<f4'),('V','<f4')]); N0=54960; N1=57120
def elementy(P):
    import requests
    f=P+'/el.npy'
    if os.path.exists(f): return np.load(f)
    A=[]; n0=0
    while True:
        for k in range(5):
            try: d=requests.get('https://ssd-api.jpl.nasa.gov/sbdb_query.api',params={'fields':'spkid,epoch_mjd,e,a,i,om,w,ma,H,G,condition_code','sb-kind':'a','full-prec':'true','limit':'200000','limit-from':str(n0)},headers=UA,timeout=900).json(); break
            except Exception as e: print(repr(e)[:150],flush=True); time.sleep(20)
        q=d['data']
        if not q: break
        A.append(np.array([[float(x) if x not in (None,'') else np.nan for x in a] for a in q])); n0+=len(q); print('elementy',n0,d['count'],flush=True); time.sleep(3)
        if n0>=int(d['count']): break
    E=np.concatenate(A); np.save(f,E); return E
def kepler(el):
    e,a,i,om,w,M=el.T; i,om,w,M=[np.radians(x) for x in (i,om,w,M)]; M=(M+np.pi)%(2*np.pi)-np.pi; E=M+e*np.sin(M)
    for _ in range(60): dE=(E-e*np.sin(E)-M)/(1-e*np.cos(E)); E=E-np.clip(dE,-.7,.7)
    n=np.sqrt(GM[0]/a**3); cE,sE=np.cos(E),np.sin(E); b=np.sqrt(1-e*e); x,y=a*(cE-e),a*b*sE; r=1-e*cE; vx,vy=-a*n*sE/r,a*n*b*cE/r; co,so,cw,sw,ci,si=np.cos(om),np.sin(om),np.cos(w),np.sin(w),np.cos(i),np.sin(i)
    P=np.stack([co*cw-so*sw*ci,so*cw+co*sw*ci,sw*si],1); Q=np.stack([-co*sw-so*cw*ci,-so*sw+co*cw*ci,cw*si],1); X=P*x[:,None]+Q*y[:,None]; V=P*vx[:,None]+Q*vy[:,None]; ob=np.radians(84381.448/3600); R=np.array([[1,0,0],[0,np.cos(ob),-np.sin(ob)],[0,np.sin(ob),np.cos(ob)]]); return X@R.T,V@R.T
def nablyud(mjd):
    """Haleakala (F51) otnositel'no centra Zemli, a.e."""
    lon,lat,h=np.radians(-156.2559),np.radians(20.7072),3.068; f=1/298.257; c=1/np.sqrt(np.cos(lat)**2+(1-f)**2*np.sin(lat)**2); rc=(6378.137*c+h)*np.cos(lat); rs=(6378.137*c*(1-f)**2+h)*np.sin(lat); g=np.radians((280.46061837+360.98564736629*(np.asarray(mjd,float)-51544.5))%360)+lon; return np.stack([rc*np.cos(g),rc*np.sin(g),np.full_like(g,rs)],-1)/AU
def postroit(P,pot,Vmx=22.6,vmx=4.):
    import requests; from jplephem.spk import SPK; from scipy.integrate._ivp import dop853_coefficients as DC
    if not os.path.exists(P+'/de440s.bsp'): open(P+'/de440s.bsp','wb').write(requests.get('https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de440s.bsp',headers=UA,timeout=600).content)
    K=SPK.open(P+'/de440s.bsp'); L=C.CDLL(T_+'/libaster.so'); dp=np.ctypeslib.ndpointer(np.float64,flags='C'); fp=np.ctypeslib.ndpointer(np.float32,flags='C'); ip=np.ctypeslib.ndpointer(np.int32,flags='C'); L.krupnye.argtypes=[C.c_int,dp,dp,C.c_int,C.c_double,dp,dp,dp,dp,dp,dp,dp]; L.krupnye.restype=None; L.schet.argtypes=[C.c_int64,dp,dp,fp,fp,ip,C.c_int,C.c_double,dp,dp,dp,dp,dp,C.c_int,dp,dp,dp,C.c_float,C.c_float,C.c_float,C.c_int]; L.schet.restype=C.c_int64; L.vzyat.argtypes=[C.c_void_p]; L.vzyat.restype=None
    def plan(jd): f=lambda a,b: K[a,b].compute(jd).T/AU; em=f(0,3); return np.stack([f(0,10),f(0,1),f(0,2),em+f(3,399),em+f(3,301),f(0,4),f(0,5),f(0,6),f(0,7),f(0,8),f(0,9)],1)
    E=elementy(P); ep=61200. if (E[:,1]==61200).mean()>.5 else float(np.median(E[:,1])); ok=(E[:,1]==ep)&(E[:,2]<.99)&(E[:,3]>0)&np.isfinite(E[:,2:9]).all(1); E=E[ok]; jd0=ep+2400000.5; X,V=kepler(E[:,2:8]); s=K[0,10].compute_and_differentiate(jd0); X=np.ascontiguousarray(X+np.array(s[0])/AU); V=np.ascontiguousarray(V+np.array(s[1])/AU); H=E[:,8].astype(np.float32); G=np.where(np.isfinite(E[:,9]),E[:,9],.15).astype(np.float32); id_=E[:,0].astype(np.int64); id3=np.where(id_>=50000000,id_,id_).astype(np.int32); q=E[:,3]*(1-E[:,2]); big=[int(np.flatnonzero(id_==20000000+n)[0]) for n in (1,2,4)]; noch=np.arange(N1,N0,-1)+.5; tn=noch+66.2/86400+2400000.5-jd0; zem=np.stack([plan(tn+jd0+d)[:,3] for d in (-.2,0,.2)],1); sol=plan(tn+jd0)[:,0]; A=np.ascontiguousarray(DC.A[:12,:12]); Bk=np.ascontiguousarray(DC.B); Cc=np.ascontiguousarray(DC.C[:12]); O=[]; t0=time.time(); print('asteroidov',len(E),'iz',len(ok),'nochej',len(noch),flush=True)
    for h,g in ((-8.,q>1.25),(-2.,q<=1.25)):
        N=int(np.ceil(-tn.min()/-h))+1; TS=(jd0+h*(np.arange(N)[:,None]+np.r_[Cc,1.][None])).ravel(); pl=np.zeros((N*13,14,3)); pl[:,:11]=plan(TS); sv=np.ascontiguousarray((plan(TS+.5)[:,0]-plan(TS-.5)[:,0])); gm=GM.copy(); gm[11:]=0; kr=np.zeros((N*13,3,3)); L.krupnye(3,np.ascontiguousarray(X[big]),np.ascontiguousarray(V[big]),N,h,A,Bk,Cc,np.ascontiguousarray(pl),sv,gm,kr); pl[:,11:]=kr; g=g.copy(); g[big]=False; j=np.flatnonzero(g); n=L.schet(len(j),np.ascontiguousarray(X[j]),np.ascontiguousarray(V[j]),H[j],G[j],id3[j],N,h,A,Bk,np.ascontiguousarray(pl),sv,GM.copy(),len(tn),np.ascontiguousarray(tn),np.ascontiguousarray(zem),np.ascontiguousarray(sol),Vmx,vmx,float(np.sin(np.radians(-33))),pot); o=np.empty(n,STR); L.vzyat(o.ctypes.data); O.append(o); print('shag',h,'asteroidov',len(j),'strok',n,round(time.time()-t0),'s',flush=True)
    o=np.concatenate(O); o['n']=noch[o['n']].astype(int); o=o[np.lexsort((o['de'],o['n']))]; np.save(P+'/ast_noch.ch.npy',o); os.replace(P+'/ast_noch.ch.npy',P+'/ast_noch.npy'); print('KONEC strok',len(o),round(o.nbytes/1e9,2),'GB',round(time.time()-t0),'s',flush=True)
class Ast:
    def __init__(s,f): s.o=np.load(f,mmap_mode='r'); n=np.asarray(s.o['n']); s.u,i=np.unique(n,return_index=True); s.a=dict(zip(s.u.tolist(),i.tolist())); s.b=dict(zip(s.u.tolist(),list(i[1:])+[len(n)]))
    def blizh(s,mjd,ra,de,R=6.):
        """blizhajshij medlennyj asteroid: (sekund, skorost' "/chas, V, nomer, rasstoyanie) ili None"""
        n=int(np.floor(mjd)); 
        if n not in s.a: return None
        q=s.o[s.a[n]:s.b[n]]; d=q['de']; w=int((R+60)/3600*1e7); i,j=np.searchsorted(d,[int(de*1e7)-w,int(de*1e7)+w]); q=np.asarray(q[i:j])
        if not len(q): return None
        dt=mjd-n-.5; r=q['ra']/1e7+180; e=q['de']/1e7; cd=np.cos(np.radians(e)); k=np.abs((r-ra+180)%360-180)*cd<.05
        if not k.any(): return None
        q,r,e,cd=q[k],r[k],e[k],cd[k]; r=np.radians(r+(q['vra']*dt+.5*q['ara']*dt*dt)/3600/cd); e=np.radians(e+(q['vde']*dt+.5*q['ade']*dt*dt)/3600); v=np.stack([np.cos(e)*np.cos(r),np.cos(e)*np.sin(r),np.sin(e)],1)*q['dist'][:,None]; ob=nablyud(mjd); ob2=nablyud(mjd+.02); p=v-ob; D=np.linalg.norm(p,axis=1); p/=D[:,None]; a0,d0=np.radians(ra),np.radians(de); u=np.array([np.cos(d0)*np.cos(a0),np.cos(d0)*np.sin(a0),np.sin(d0)]); sep=np.linalg.norm(np.cross(p,u),axis=1)*206264.806; m=int(np.argmin(sep)); 
        if sep[m]>R: return None
        es=np.array([-np.sin(a0),np.cos(a0),0]); en=np.array([-np.sin(d0)*np.cos(a0),-np.sin(d0)*np.sin(a0),np.cos(d0)]); w=(ob2-ob)/.02/D[m]*206264.806; return float(sep[m]),float(np.hypot(q['vra'][m]+q['ara'][m]*dt-w@es,q['vde'][m]+q['ade'][m]*dt-w@en)/24),float(q['V'][m]),int(q['id'][m]),float(D[m])
if __name__=='__main__': postroit(sys.argv[1],int(sys.argv[2]))
