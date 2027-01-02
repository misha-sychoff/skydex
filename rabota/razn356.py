# N356 razn356.py : raznostnye zamery odnogo yadra na snimkah CFHT (CADC) i DECam (NOIRLab): privyazka po zvyozdam, privedenie k odnoj rezkosti yadrom Alarda-Laptona, tochka v raznosti
# python3 razn356.py <spisok.csv: inst,obs,f,mjd,gr[,md5,ccd]> <ra> <de> <papka> ; gr - imya stopki (data), 'ref' - obrazec etogo fil'tra
import sys,io,os,time,json,threading,warnings,requests,numpy as np,pandas as pd; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor as TPE
from astropy.io import fits; from astropy.wcs import WCS; from scipy import ndimage as nd; from scipy.spatial import cKDTree
H={'User-Agent':'python-requests (citizen astronomy research)'}; PX=.2; N=int(os.environ.get('NN','601')); HF=(N-1)//2; loc=threading.local()
def S():
    if not hasattr(loc,'s'): loc.s=requests.Session(); loc.s.headers.update(H)
    return loc.s
def vzyat(z,O,RA,DE):
    f=f"{O}/{z['inst']}_{z['obs']}.npz"
    if os.path.exists(f):
        q=np.load(f,allow_pickle=True); return q['d'],fits.Header.fromstring(str(q['h']))
    for k in range(4):
        try:
            if z['inst']=='cfht':
                r=S().get('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync',params=dict(ID=f"cadc:CFHT/{z['obs']}.fits.fz",CIRCLE=f'{RA} {DE} {HF*PX*1.5/3600:.5f}'),timeout=170)
                h=fits.open(io.BytesIO(r.content)); e=[x for x in h if x.data is not None and x.data.ndim==2]
                def vnutri(x):
                    a,b=WCS(x.header).celestial.all_world2pix(RA,DE,0); return 0<a<x.data.shape[1] and 0<b<x.data.shape[0]
                e=[x for x in e if vnutri(x)]
                if not e: return None
                hd=e[0].header; 
                for c in ('EXPTIME','MJD-OBS','PHOT_C','FILTER'):
                    if c not in hd and c in h[0].header: hd[c]=h[0].header[c]
                d=e[0].data.astype(np.float32)
            else:
                i=int(z['ccd']); i=i-1 if (i>2 and 56600<z['mjd']<57740) else i
                for _ in range(3):
                    r=S().get(f"https://astroarchive.noirlab.edu/api/retrieve/{z['md5']}/",params=dict(hdus=f'0,{i}'),timeout=170); h=fits.open(io.BytesIO(r.content)); n=h[1].header.get('CCDNUM')
                    if n==int(z['ccd']) or n is None: break
                    i+=int(z['ccd'])-n
                hd=h[1].header; hd['EXPTIME']=h[0].header.get('EXPTIME',hd.get('EXPTIME',1)); D=h[1].data.astype(np.float32); a,b=[float(v) for v in WCS(hd).all_world2pix(RA,DE,0)]; m=int(HF*PX*1.5/.262); x0,y0=max(int(a)-m,0),max(int(b)-m,0); d=D[y0:int(b)+m+1,x0:int(a)+m+1]; hd['CRPIX1']-=x0; hd['CRPIX2']-=y0
            np.savez_compressed(f,d=d,h=hd.tostring()); return d,hd
        except Exception as ex: er=repr(ex)[:120]; time.sleep(3+3*k)
    print('ne vzyat',z['inst'],z['obs'],er,flush=True); return None
def zvezdy(RA,DE,O):
    f=O+'/sdss.csv'
    if os.path.exists(f): return pd.read_csv(f)
    for k in range(4):
        try:
            r=requests.get('https://vizier.idia.ac.za/viz-bin/asu-tsv',params={'-source':'V/154/sdss16','-c':f'{RA:.6f} {DE:+.6f}','-c.rs':'110','-out.max':'5000','mode':'1'},timeout=90,headers=H); L=[x for x in r.text.split('\n') if x and not x.startswith('#')]
            d=pd.read_csv(io.StringIO('\n'.join([L[0]]+L[3:])),sep='\t',usecols=['RA_ICRS','DE_ICRS','class','umag','gmag','rmag','imag','zmag']).apply(pd.to_numeric,errors='coerce'); d.to_csv(f,index=False); return d
        except Exception as ex: time.sleep(4)
def tan(ra,de,R,D): r,d,R,D=map(np.radians,(ra,de,R,D)); q=np.sin(D)*np.sin(d)+np.cos(D)*np.cos(d)*np.cos(r-R); return np.cos(d)*np.sin(r-R)/q*206264.8,(np.cos(D)*np.sin(d)-np.sin(D)*np.cos(d)*np.cos(r-R))/q*206264.8
def centr(q,x,y,r=4.):
    for _ in range(6):
        X,Y=int(round(x)),int(round(y)); m=int(r*2.5)
        if X<m or Y<m or X>=q.shape[1]-m or Y>=q.shape[0]-m: return None
        yy,xx=np.mgrid[Y-m:Y+m+1,X-m:X+m+1]; p=q[Y-m:Y+m+1,X-m:X+m+1]; w=np.exp(-((xx-x)**2+(yy-y)**2)/2/(r/2.)**2)*p; s=w.sum()
        if not np.isfinite(s) or s<=0: return None
        nx,ny=(w*xx).sum()/s,(w*yy).sum()/s; dx,dy=2*(nx-x),2*(ny-y); x+=np.clip(dx,-2,2); y+=np.clip(dy,-2,2)
        if np.hypot(dx,dy)<.005: break
    return x,y
def setka(d,hd,KAT,RA,DE):
    """snimok -> obshchaya setka PX sek/piks (sever vverh, vostok vlevo); poyasnenie: affinnaya privyazka po zvyozdam SDSS"""
    d=d.astype(float).copy(); d[~np.isfinite(d)]=np.nan; m=np.nanmedian(d); s=1.4826*np.nanmedian(abs(d-m)); d[d<m-15*s]=np.nan; q=np.where(np.isfinite(d),d-m,0.); wc=WCS(hd).celestial; px=np.sqrt(abs(np.linalg.det(wc.pixel_scale_matrix)))*3600
    g=nd.gaussian_filter(q,.35/px*2); sg=1.4826*np.median(abs(g-np.median(g))); pk=(g==nd.maximum_filter(g,9))&(g>8*sg); yy,xx=np.nonzero(pk); c=np.c_[xx,yy].astype(float); K=KAT[(KAT.rmag<22)&(KAT.rmag>14)]; X,Y=wc.all_world2pix(K.RA_ICRS,K.DE_ICRS,0); D=(c[:,None,:]-np.c_[X,Y][None]).reshape(-1,2); D=D[(abs(D)<35/px).all(1)]
    n=cKDTree(D).query_ball_point(D,.5/px,return_length=True); i=int(np.argmax(n)); sh=np.median(D[np.hypot(*(D-D[i]).T)<.6/px],0); Z=K[(K['class']==6)&(K.rmag<21.3)&(K.rmag>15)]; zx,zy=wc.all_world2pix(Z.RA_ICRS,Z.DE_ICRS,0); tx,ty=tan(Z.RA_ICRS.values,Z.DE_ICRS.values,RA,DE); P=[]
    sat=np.nanpercentile(d,99.99) if np.isfinite(d).any() else 1e9
    for a,b,u,v,mr in zip(zx+sh[0],zy+sh[1],tx,ty,Z.rmag):
        o=centr(q,a,b,.9/px)
        if o is not None and np.hypot(o[0]-a,o[1]-b)<1.2/px: P.append((u,v,*o,mr))
    P=np.array(P)
    if len(P)<5: return None
    k=np.ones(len(P),bool)
    for _ in range(4):
        M=np.c_[np.ones(k.sum()),P[k,0],P[k,1]]; cx=np.linalg.lstsq(M,P[k,2],rcond=None)[0]; cy=np.linalg.lstsq(M,P[k,3],rcond=None)[0]; M=np.c_[np.ones(len(P)),P[:,0],P[:,1]]; r=np.hypot(M@cx-P[:,2],M@cy-P[:,3])*px; s2=max(1.4826*np.median(r[k]),.01); k=r<3*s2+.02
        if k.sum()<5: return None
    jj,ii=np.mgrid[-HF:HF+1,-HF:HF+1]; u=-ii*PX; v=jj*PX; xx=cx[0]+cx[1]*u+cx[2]*v; yy=cy[0]+cy[1]*u+cy[2]*v; bad=~np.isfinite(d); I=nd.map_coordinates(q,[yy,xx],order=3,mode='constant',cval=np.nan)*(PX/px)**2; B=nd.map_coordinates(nd.binary_dilation(bad,iterations=1).astype(float),[yy,xx],order=1,mode='constant',cval=1.); I[B>.05]=np.nan
    # ostatok fona
    f=np.nanmedian(I); sf=1.4826*np.nanmedian(abs(I-f)); I=I-f; return I,sf,dict(nz=int(k.sum()),ost=round(float(np.sqrt(np.mean(r[k]**2)/2)),3),sh=[round(float(a*px),2) for a in sh])
def krug(I,x,y,r,r1=6.,r2=10.):
    X,Y=int(round(x)),int(round(y)); m=int(r2/PX)+2
    if X<m or Y<m or X>=I.shape[1]-m or Y>=I.shape[0]-m: return None
    p=I[Y-m:Y+m+1,X-m:X+m+1]; yy,xx=np.mgrid[-m:m+1,-m:m+1]; q=np.hypot(xx-(x-X),yy-(y-Y))*PX; k=(q>r1)&(q<r2)&np.isfinite(p); b=p[k]
    if k.sum()<200: return None
    for _ in range(3): md=np.median(b); sg=1.4826*np.median(abs(b-md)); b=b[abs(b-md)<3*sg]
    w=np.clip((r-q)/PX+.5,0,1)
    if np.isnan(p[w>0]).any(): return None
    return float(((np.nan_to_num(p)-md)*w).sum()),float(sg*np.sqrt((w**2).sum())),p-md,sg
def fwhm(I,XY):
    o=[]
    for x,y in XY:
        a=krug(I,x,y,3.)
        if a is None or a[0]<80*a[1]: continue
        p=a[2]; m=p.shape[0]//2; yy,xx=np.mgrid[-m:m+1,-m:m+1]; q=np.hypot(xx-(x-round(x)),yy-(y-round(y)))*PX; f=[np.nansum(p*(q<r)) for r in (.6,2.5)]; 
        # FWHM iz doli potoka v 0,6 sek dlya gaussiany
        t=f[0]/f[1]
        if .03<t<.98: o.append(.6*np.sqrt(np.log(2)/-np.log(1-t))*2)
    return float(np.median(o)) if len(o)>=3 else np.nan,len(o)
def bazis(sig=(.35,.75,1.5),pol=(4,2,1),R=3.4):
    m=int(R/PX); yy,xx=np.mgrid[-m:m+1,-m:m+1]*1.; B=[]
    for s,p in zip(sig,pol):
        g=np.exp(-(xx**2+yy**2)*PX**2/2/s**2)
        for a in range(p+1):
            for b in range(p+1-a): k=g*(xx/m)**a*(yy/m)**b; B.append(k)
    K=[]; k0=B[0]/B[0].sum()
    for i,k in enumerate(B):
        s=k.sum(); K.append(k0 if i==0 else (k/s-k0 if abs(s)>1e-3*abs(k).sum() else k/abs(k).sum()))
    return np.array(K)
def podgon_yadra(A,Bt,XY,sA,sB,K,rs=14):
    """yadro k: k*A ~ Bt po oblastyam vokrug zvyozd. Vozvrashchaet kojefficienty, fon"""
    C=[nd.convolve(np.nan_to_num(A),k,mode='constant') for k in K] if A.size<40000 else [fft(np.nan_to_num(A),k) for k in K]; X=[]; Y=[]; W=[]
    for x,y in XY:
        a,b=int(round(x)),int(round(y)); sl=(slice(b-rs,b+rs+1),slice(a-rs,a+rs+1)); t=Bt[sl]; 
        if t.shape!=(2*rs+1,2*rs+1) or np.isnan(t).any() or np.isnan(A[b-rs-17:b+rs+18,a-rs-17:a+rs+18]).any(): continue
        X.append(np.stack([c[sl].ravel() for c in C]+[np.ones(t.size)])); Y.append(t.ravel()); W.append(1/(sB**2+sA**2+(.01*np.abs(t.ravel()))**2+np.clip(t.ravel(),0,None)*sB**2/max(8*sB,1e-9)))
    if len(Y)<4: return None
    X=np.concatenate(X,1); Y=np.concatenate(Y); W=np.concatenate(W); k=np.ones(len(Y),bool)
    for _ in range(3): M=(X[:,k]*W[k])@X[:,k].T; M+=np.eye(len(M))*1e-6*np.trace(M)/len(M); c=np.linalg.solve(M,(X[:,k]*W[k])@Y[k]); r=(Y-c@X)*np.sqrt(W); k=abs(r)<max(5*1.4826*np.median(abs(r)),5)
    return c,sum(ci*Ci for ci,Ci in zip(c[:-1],C))+c[-1],np.tensordot(c[:-1],K,1),float(1.4826*np.median(abs(r))),len(W)//(2*rs+1)**2
def fft(a,k): from scipy.signal import fftconvolve; return fftconvolve(a,k,mode='same')
def psf(I,XY,R=17):
    o=[]; yy,xx=np.mgrid[-R:R+1,-R:R+1]*1.
    for x,y in XY:
        a=krug(I,x,y,2.6)
        if a is None or a[0]<100*a[1]: continue
        X,Y=int(round(x)),int(round(y)); p=nd.map_coordinates(np.nan_to_num(I),[yy+y,xx+x],order=3); o.append(p/a[0])
    if len(o)<3: return None
    P=np.median(o,0); q=np.hypot(xx,yy); P-=np.median(P[q>R-2]); P[q>R]=0; return P/P.sum()
def tochka(D,P,x0,y0,sg,sv=3.,R=9):
    """PSF-zamer v raznosti: svobodnoe polozhenie v predelah sv pikselej; i zamer v zadannom meste"""
    from scipy.optimize import minimize
    X,Y=int(round(x0)),int(round(y0)); p=D[Y-R:Y+R+1,X-R:X+R+1]; c=P.shape[0]//2; yy,xx=np.mgrid[-R:R+1,-R:R+1]*1.
    if np.isnan(p).any(): return None
    def m(dx,dy): return nd.map_coordinates(P,[yy-(y0-Y)-dy+c,xx-(x0-X)-dx+c],order=3,mode='constant')
    def lin(dx,dy): w=m(dx,dy); M=np.stack([w.ravel(),np.ones(w.size)]); G=M@M.T; s=np.linalg.solve(G,M@p.ravel()); return s,((p.ravel()-s@M)**2).sum(),np.linalg.inv(G)[0,0]
    s0,c0,v0=lin(0,0); r=minimize(lambda t:lin(*t)[1],[0,0],method='Nelder-Mead',options=dict(xatol=.005,fatol=1e-4*c0)); dx,dy=np.clip(r.x,-sv,sv); s1,c1,v1=lin(dx,dy); return dict(F0=s0[0],e0=sg*np.sqrt(v0),F=s1[0],e=sg*np.sqrt(v1),dx=float(dx*PX),dy=float(dy*PX),chi=float(c1/sg**2/(p.size-4)))
def main(fc,RA,DE,O):
    os.makedirs(O,exist_ok=True); Z=pd.read_csv(fc,dtype=dict(obs=str)); KAT=zvezdy(RA,DE,O); print('zvyozd SDSS',len(KAT),int((KAT['class']==6).sum()),flush=True); L=Z.to_dict('records')
    with TPE(4) as ex: V=list(ex.map(lambda z:vzyat(z,O,RA,DE),L))
    tx,ty=tan(KAT.RA_ICRS.values,KAT.DE_ICRS.values,RA,DE); KAT=KAT.assign(x=HF-tx/PX,y=HF+ty/PX); ST={}
    Zv=KAT[(KAT['class']==6)&(KAT.x>45)&(KAT.x<N-45)&(KAT.y>45)&(KAT.y<N-45)]; T=cKDTree(KAT[KAT.rmag<22.5][['x','y']]); 
    def odin(a):
        z,v=a
        if v is None: return z,None
        try: return z,setka(v[0],v[1],KAT,RA,DE)
        except Exception as ex: print('setka',z['obs'],repr(ex)[:120],flush=True); return z,None
    R=[odin(a) for a in zip(L,V)]
    for (i,f),g in Z.groupby(['inst','f']):
        fx=f[0]; U={}; zz=Zv[(Zv[fx+'mag']>15.5)&(Zv[fx+'mag']<20.8)]; d2,_=T.query(zz[['x','y']].values,k=2); zz=zz[d2[:,1]>3.2/PX]; XY=zz[['x','y']].values; mg=zz[fx+'mag'].values
        for z,s in R:
            if z['inst']!=i or z['f']!=f or s is None: continue
            I,sf,inf=s; q=[(krug(I,x,y,2.6),m) for (x,y),m in zip(XY,mg)]; q=np.array([(m+2.5*np.log10(a[0])) for a,m in q if a is not None and a[0]>25*a[1]])
            if len(q)<3: print('malo zvyozd',z['obs'],len(q)); continue
            zp=np.median(q); k=10**((23.9-zp)/2.5); fw,nf=fwhm(I,XY); U.setdefault(z['gr'],[]).append((I*k,sf*k,fw,z['mjd'])); print(i,f,z['gr'],z['obs'],'zv',inf['nz'],'ost',inf['ost'],'sdv',inf['sh'],'zp',round(float(zp),3),'±',round(float(1.4826*np.median(abs(q-zp))),3),len(q),'fwhm',round(fw,2),'shum mkYan/piks',round(sf*k,3),flush=True)
        for gr,u in U.items():
            w=np.array([1/a[1]**2 for a in u]); A=np.stack([a[0] for a in u]); w_=np.where(np.isfinite(A),w[:,None,None],0)
            if len(u)>=4: md=np.nanmedian(A,0); A=np.where(abs(A-md)<6*np.array([a[1] for a in u])[:,None,None]+.1*abs(md),A,np.nan); w_=np.where(np.isfinite(A),w[:,None,None],0)
            I=np.where(w_.sum(0)>.4*w.sum(),np.nansum(np.nan_to_num(A)*w_,0)/np.maximum(w_.sum(0),1e-12),np.nan); sf=1.4826*np.nanmedian(abs(I-np.nanmedian(I))); ST[(i,f,gr)]=(I-np.nanmedian(I),sf,np.nanmean([a[2] for a in u]),np.mean([a[3] for a in u]),len(u))
        ST[(i,f,'_XY')]=XY
    out=[]; stam={}; K=bazis()
    for (i,f,gr),v in list(ST.items()):
        if gr in ('_XY','ref') or (i,f,'ref') not in ST: continue
        XY=ST[(i,f,'_XY')]; A,sA,fA,_,nA=ST[(i,f,'ref')]; B,sB,fB,t,nB=v; XY=np.array([p for p in XY if 50<p[0]<N-50 and 50<p[1]<N-50]); o=dict(inst=i,f=f,gr=gr,mjd=t,n=nB,fw=fB,fwref=fA)
        # k bolee rezkomu primenyaem yadro
        if not(fA<=fB*1.02): r=podgon_yadra(B,A,XY,sB,sA,K); znak=-1
        else: r=podgon_yadra(A,B,XY,sA,sB,K); znak=1
        if r is None: print('net yadra',i,f,gr); continue
        c,M,yad,chk,nz=r; D=(B-M) if znak==1 else (M-A)
        if znak==-1: D=D/yad.sum()   # v shkale B
        PP=psf(B if znak==1 else M,XY); sD=1.4826*np.nanmedian(abs(D-np.nanmedian(D))); o.update(yadro_summa=float(yad.sum()),chi_zv=chk,nzv=nz,znak=znak,sD=float(sD))
        if PP is None: print('net psf',i,f,gr); continue
        ga=centr(np.nan_to_num(A),HF,HF,4.5); tk=tochka(D,PP,ga[0],ga[1],sD); 
        if tk is None: print('dyra',i,f,gr); continue
        o.update(tk,yx=ga[0]-HF,yy=ga[1]-HF); ko=[]
        for (x,y) in XY:
            q=tochka(D,PP,x,y,sD); a=krug(B,x,y,2.6)
            if q and a: ko.append((q['F0']/a[0],a[0],q['F0'],q['e0']))
        ko=np.array(ko); o['zv_ost']=float(1.4826*np.median(abs(ko[:,0]))) if len(ko) else np.nan; pu=[]
        rng=np.random.default_rng(1)
        for _ in range(400):
            x,y=rng.uniform(60,N-60,2)
            if T.query([x,y])[0]<3.5/PX: continue
            q=tochka(D,PP,x,y,sD)
            if q: pu.append(q['F0'])
            if len(pu)>=60: break
        o['pust']=float(1.4826*np.median(abs(np.array(pu)-np.median(pu)))) if len(pu)>10 else np.nan; C=krug(B,ga[0],ga[1],2.6); o['Fgal']=C[0] if C else np.nan; out.append(o); s=slice(HF-60,HF+61); stam[f'{i}_{f}_{gr}']=np.stack([B[s,s],(M if znak==1 else A)[s,s],D[s,s]]).astype(np.float32)
        print({a:(round(b,3) if isinstance(b,float) else b) for a,b in o.items()},flush=True)
    pd.DataFrame(out).to_csv(O+'/zamery.csv',index=False); np.savez_compressed(O+'/marki.npz',**stam); print('KONEC',flush=True)
if __name__=='__main__': main(sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4])
