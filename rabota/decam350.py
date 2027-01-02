# №350: прямые замеры на снимках DECam (по одному кристаллу через API архива NOIRLab) и на сложенных снимках Legacy Surveys DR10
import sys,json,io,os,time,re,requests,numpy as np,pandas as pd,warnings,threading; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor as TPE
from astropy.io import fits; from astropy.wcs import WCS
H={'User-Agent':'python-requests (citizen astronomy research)'}; A='https://astroarchive.noirlab.edu/api/'; loc=threading.local()
def S():
    if not hasattr(loc,'s'): loc.s=requests.Session()
    return loc.s
def najti(ekz):
    b=re.sub(r'_oo[a-z]_.*$','',ekz); v=ekz.split('_')[-1]
    j={"outfields":["md5sum","archive_filename","prod_type","filesize"],"search":[["archive_filename",b+'_ooi',"contains"]]}
    for k in range(5):
        try:
            r=S().post(A+'adv_search/find/?limit=20',json=j,headers=H,timeout=150)
            if r.status_code==200:
                L=[x for x in r.json()[1:] if x['prod_type']=='image']
                if not L: return None
                L.sort(key=lambda x:(x['archive_filename'].endswith('ls9.fits.fz'),not x['archive_filename'].endswith(v+'.fits.fz'),x['archive_filename'])); return L[0]['md5sum'],L[0]['archive_filename'].split('/')[-1]
        except Exception as e: pass
        time.sleep(4+4*k)
    return None
def kadr(md5,ccd,mjd):
    i=ccd-1 if (ccd>2 and 56600<mjd<57740) else ccd
    for k in range(5):
        try:
            r=S().get(A+f'retrieve/{md5}/',params=dict(hdus=f'0,{i}'),headers=H,timeout=170)
            if r.status_code==200 and len(r.content)>20000:
                h=fits.open(io.BytesIO(r.content)); n=h[1].header.get('CCDNUM')
                if n==ccd: return h[0].header,h[1].header,h[1].data.astype(np.float32)
                if n is None: return None
                i+=ccd-n; continue
        except Exception as e: pass
        time.sleep(4+4*k)
    return None
def ls(ra,de,n=480):
    for k in range(5):
        try:
            r=S().get('https://www.legacysurvey.org/viewer/fits-cutout',params=dict(ra=f'{ra:.6f}',dec=f'{de:.6f}',layer='ls-dr10',pixscale='0.262',bands='griz',size=str(n)),headers=H,timeout=120)
            if r.status_code==200 and r.content[:6]==b'SIMPLE': h=fits.open(io.BytesIO(r.content)); return h[0].data.astype(np.float32)*3.631,WCS(h[0].header).celestial
        except Exception as e: pass
        time.sleep(4+4*k)
    return None
def krug(D,x,y,r=5.72,r1=19.,r2=30.):
    """поток в круге и шум неба в круге; небо из кольца 5-8 секунд"""
    X,Y=int(round(x)),int(round(y)); m=34
    if X<m or Y<m or X>=D.shape[1]-m or Y>=D.shape[0]-m: return None
    P=D[Y-m:Y+m+1,X-m:X+m+1]; yy,xx=np.mgrid[-m:m+1,-m:m+1]; d=np.hypot(xx-(x-X),yy-(y-Y)); k=P[(d>r1)&(d<r2)&np.isfinite(P)&(P!=0)]
    if len(k)<300: return None
    for _ in range(4): q=np.median(k); s=1.4826*np.median(abs(k-q)); k=k[abs(k-q)<3*s]
    w=np.clip(r+.5-d,0,1); c=P[w>0]
    if (~np.isfinite(c)).any() or (c==0).mean()>.05: return None
    return float(((P-q)*w).sum()),float(s*np.sqrt(w.sum())*1.15)
def delo(z):
    nn,ra,de,eks,ccd,mjd,f,F0=z; o=dict(nn=nn,eks=eks,ccd=ccd,mjd=mjd,f=f,ok=0)
    try:
        a=najti(eks)
        if a is None: return dict(o,pr='net fajla'),None
        k=kadr(a[0],ccd,mjd)
        if k is None: return dict(o,pr='net kadra'),None
        h0,h1,D=k; w=WCS(h1); mz=h0.get('MAGZERO') or h1.get('MAGZERO'); u=10**((23.9-float(mz))/2.5); D=D*u; x,y=[float(v) for v in w.all_world2pix(ra,de,0)]; o.update(x=x,y=y,mz=float(mz),fajl=a[1])
        L=LS(nn,ra,de)
        if L is None: return dict(o,pr='net LS'),None
        I,wl=L; lx,ly=[float(v) for v in wl.all_world2pix(ra,de,0)]; bi={'g':[0],'r':[1],'i':[2],'z':[3],'Y':[3],'VR':[0,1]}[f]; R=np.mean([I[b] for b in bi],0)
        if not np.isfinite(R).any() or R.std()==0: o['ref']='pusto'
        # нуль-пункт и сдвиг по соседним источникам сложенного снимка
        from scipy.ndimage import maximum_filter,gaussian_filter,center_of_mass
        G=gaussian_filter(np.nan_to_num(R),1.5); pk=np.argwhere((G==maximum_filter(G,15))&(G>.25)); Q=[]; sdv=[]
        for yy,xx in pk[:1500]:
            if np.hypot(xx-lx,yy-ly)<14 or not(36<xx<444 and 36<yy<444): continue
            c=krug(R,xx,yy)
            if c is None or c[0]<12: continue
            p=w.all_world2pix(*[float(v) for v in wl.all_pix2world(xx,yy,0)],0); g=krug(D,float(p[0]),float(p[1]))
            if g is None: continue
            Q.append((g[0]/c[0],c[0]))
        q=np.array([a_ for a_,_ in Q]); zp=float(np.median(q)) if len(q)>=3 else 1.; o.update(nzv=len(q),zp=zp,zps=float(1.4826*np.median(abs(q-zp))) if len(q)>=3 else np.nan)
        if len(q)<3 or not .5<zp<2: zp=1. if len(q)<3 else zp
        D=D/zp; m=krug(D,x,y); c=krug(R,lx,ly)
        if m is None: return dict(o,pr='kraj'),None
        F_,e_=m; C_=c[0] if c else 0.; o.update(F=F_,e=e_,C=C_,d=F_-C_,s=float(np.hypot(e_,.08*abs(C_))),ok=1); K=[]
        for t in range(8):
            a_=t*np.pi/4; dx,dy=26.7*np.cos(a_),26.7*np.sin(a_); c2=krug(R,lx+dx,ly+dy); p=w.all_world2pix(*[float(v) for v in wl.all_pix2world(lx+dx,ly+dy,0)],0); g2=krug(D,float(p[0]),float(p[1]))
            if c2 is None or g2 is None or c2[0]>2: continue
            K.append((g2[0]-c2[0],float(np.hypot(g2[1],.08*abs(c2[0])))))
        o['kontr']=json.dumps([(round(a_,2),round(b_,2)) for a_,b_ in K]); X,Y=int(round(x)),int(round(y)); st=np.zeros((61,61),np.float32); P=D[max(Y-30,0):Y+31,max(X-30,0):X+31]; st[:P.shape[0],:P.shape[1]]=P; lX,lY=int(round(lx)),int(round(ly)); return o,(st,R[lY-30:lY+31,lX-30:lX+31])
    except Exception as e: return dict(o,pr=repr(e)[:150]),None
_L={}; _lk=threading.Lock()
def LS(nn,ra,de):
    with _lk: v=_L.get(nn,0)
    if isinstance(v,int):
        v=ls(ra,de)
        with _lk: _L[nn]=v
    return v
def main(fz,O,NP):
    os.makedirs(O,exist_ok=True); Z=pd.read_csv(fz); f=O+'/zamery.csv'; G=pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(); est=set(zip(G.nn,G.eks)) if len(G) else set(); R=G.to_dict('records') if len(G) else []; W=[tuple(r) for r in Z[['nn','ra','de','exposure','ccd','mjd','f','F0']].itertuples(index=False) if (r.nn,r.exposure) not in est]; ST={}; t0=time.time(); print(len(Z),'zadanij, ostalos',len(W),flush=True)
    with TPE(NP) as ex:
        for i,(o,st) in enumerate(ex.map(delo,W)):
            R.append(o)
            if st is not None: ST[f"{o['nn']}|{o['eks']}"]=st
            if i%20==19 or i==len(W)-1: pd.DataFrame(R).to_csv(f,index=False); np.savez_compressed(f'{O}/marki_{int(t0)}.npz',**{k:np.stack(v) for k,v in ST.items()}); print(time.strftime('%H:%M:%S',time.gmtime()),i+1,len(W),'ok',sum(r.get('ok',0)==1 for r in R),f'{time.time()-t0:.0f} s',flush=True)
    print('KONEC',flush=True)
if __name__=='__main__': main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
