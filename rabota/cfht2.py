# №350: CFHT, второй проход. Привязка каждой вырезки по звёздам Pan-STARRS (шапка CFHT промахивается на секунды дуги), нуль-пункт по тем же звёздам, поток в круге на месте вспышки
import sys,io,json,glob,time,os,re,warnings,numpy as np,pandas as pd,requests
from scipy import ndimage as nd
from astropy.io import fits
from astropy.wcs import WCS
warnings.filterwarnings('ignore'); P=pd.read_csv(sys.argv[1]).set_index('nn'); O=sys.argv[2]; H={'User-Agent':'python-requests (citizen astronomy research)'}
def ps1(nn):
    f=f'{O}/ps1_{nn}.csv'
    if os.path.exists(f): return pd.read_csv(f)
    for k in range(4):
        try:
            r=requests.get('http://vizier.idia.ac.za/viz-bin/asu-tsv',params={'-source':'II/349/ps1','-c':f'{P.ra[nn]} {P.de[nn]}','-c.rm':'1.4','-out.max':'2000','-out':['RAJ2000','DEJ2000','gmag','rmag','imag','zmag','ymag','Nd']},timeout=90,headers=H)
            L=[x for x in r.text.split('\n') if x and not x.startswith('#')]; 
            if len(L)<4: time.sleep(3); continue
            d=pd.read_csv(io.StringIO('\n'.join([L[0]]+L[3:])),sep='\t'); d=d.apply(pd.to_numeric,errors='coerce'); d.to_csv(f,index=False); return d
        except Exception as e: time.sleep(4)
    return None
def krug(d,x,y,r1,r2,r3):
    x0,y0=int(x),int(y); R=int(r3)+2; a,b=max(y0-R,0),max(x0-R,0); s=d[a:y0+R+1,b:x0+R+1]; yy,xx=np.mgrid[a:a+s.shape[0],b:b+s.shape[1]]; q=np.hypot(xx-x,yy-y); k=(q>r2)&(q<r3)&np.isfinite(s)
    if k.sum()<40: return None
    v=s[k]; m=np.median(v); g=1.4826*np.median(abs(v-m)); v=v[abs(v-m)<3*g]; m=np.median(v); g=v.std(); w=np.zeros(s.shape); u=(np.arange(5)-2)/5
    for i in u:
        for j in u: w+=(np.hypot(xx+i-x,yy+j-y)<r1)/25
    z=w>0
    if not np.isfinite(s[z]).all() or w.sum()<.97*np.pi*r1**2: return None
    return ((s-m)*w)[z].sum(),g*np.sqrt((w**2).sum())*1.15,m,g
out=[]
for fn in sorted(glob.glob(O+'/*_*.fits')):
    nn,obs=os.path.basename(fn)[:-5].split('_'); nn=int(nn); cat=ps1(nn)
    if cat is None or len(cat)<4: print(nn,obs,'net kataloga',flush=True); continue
    try: hl=fits.open(fn)
    except Exception: continue
    for e in hl:
        if e.data is None or e.data.ndim!=2: continue
        hd=e.header; d=e.data.astype(float); d[d<=0]=np.nan; wc=WCS(hd).celestial; x,y=map(float,wc.all_world2pix(P.ra[nn],P.de[nn],0)); px=np.sqrt(abs(np.linalg.det(wc.pixel_scale_matrix)))*3600
        if not(0<x<d.shape[1] and 0<y<d.shape[0]): continue
        m=np.nanmedian(d); s=1.4826*np.nanmedian(abs(d-m)); q=np.where(np.isfinite(d),d-m,0); g=nd.gaussian_filter(q,1.6); sg=1.4826*np.median(abs(g-np.median(g))); pk=(g==nd.maximum_filter(g,7))&(g>6*sg); yy,xx=np.nonzero(pk); c=np.c_[xx,yy].astype(float)
        if len(c)<4: continue
        for i,(a,b) in enumerate(c):
            a,b=int(a),int(b); t=np.clip(q[max(b-3,0):b+4,max(a-3,0):a+4],0,None); yy2,xx2=np.mgrid[max(b-3,0):max(b-3,0)+t.shape[0],max(a-3,0):max(a-3,0)+t.shape[1]]; c[i]=[(t*xx2).sum()/max(t.sum(),1e-9),(t*yy2).sum()/max(t.sum(),1e-9)]
        cc=cat[(cat.imag<22.3)|(cat.rmag<22.5)]; X,Y=wc.all_world2pix(cc.RAJ2000,cc.DEJ2000,0); D=c[:,None,:]-np.c_[X,Y][None]; D=D.reshape(-1,2); D=D[(abs(D)<30/px).all(1)]
        if len(D)<5: continue
        n=(np.hypot(D[:,None,0]-D[None,:,0],D[:,None,1]-D[None,:,1])<.5/px).sum(1); i=n.argmax(); k=np.hypot(*(D-D[i]).T)<.6/px; sh=np.median(D[k],0); nz=int(k.sum()); vtor=int(n[np.hypot(*(D-D[i]).T)>2/px].max()) if (np.hypot(*(D-D[i]).T)>2/px).any() else 0
        # уточнение с поворотом/масштабом при 5+ звёздах
        fx=next((z for z in 'griz' if str(hd.get('FILTER') or hl[0].header.get('FILTER') or '').strip().startswith(z)),None); r1=1.0/px; zpv=[]; 
        if fx:
            for a,b,mg,mi in zip(X+sh[0],Y+sh[1],cc[fx+'mag'],cc.imag):
                if 17<mg<21.3 and 15<a<d.shape[1]-15 and 15<b<d.shape[0]-15:
                    t=krug(d,a,b,r1,4/px,8/px)
                    if t and t[0]>20*t[1]: zpv.append(mg+2.5*np.log10(t[0]))
        zp=np.median(zpv) if len(zpv)>=2 else np.nan; et=float(hd.get('EXPTIME') or hl[0].header.get('EXPTIME') or 1)
        pc=hd.get('PHOT_C') or hl[0].header.get('PHOT_C'); zh=(float(pc)+2.5*np.log10(et)) if pc else np.nan
        t=krug(d,x+sh[0],y+sh[1],r1,4/px,9/px)
        if t is None: continue
        z=zp if np.isfinite(zp) else zh-.25; k=10**((23.9-z)/2.5); out.append(dict(nn=nn,obs=obs,f=str(hd.get('FILTER') or hl[0].header.get('FILTER')),mjd=float(hd.get('MJD-OBS') or hl[0].header.get('MJD-OBS') or 0),et=et,px=px,dx=sh[0]*px,dy=sh[1]*px,nz=nz,vtor=vtor,zp=zp,zps=np.std(zpv) if len(zpv)>1 else np.nan,nzp=len(zpv),zh=zh,F=t[0]*k,e=t[1]*k))
pd.DataFrame(out).to_csv(O+'2.csv',index=False); print('KONEC',len(out),flush=True)
