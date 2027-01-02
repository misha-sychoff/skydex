# №350: вырезки CFHT (MegaPrime, WIRCam) у мест вспышек: поток в круге на месте вспышки, кадры тех же недель и других лет
import sys,io,json,base64,lzma,time,os,warnings,numpy as np,requests,csv
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings('ignore')
from astropy.io import fits
from astropy.wcs import WCS
L,M=json.loads(lzma.decompress(base64.b85decode(open(sys.argv[1]).read().strip()))); O=sys.argv[2]; os.makedirs(O,exist_ok=True)
U='https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync'; H={'User-Agent':'python-requests (citizen astronomy research)'}
def vzyat(a):
    nn,obs,ins,f,mjd,v=a; ra,de=M[str(nn)]; fn=f'{O}/{nn}_{obs}.fits'
    if not os.path.exists(fn):
        for k in range(3):
            try:
                r=requests.get(U,params={'ID':f'cadc:CFHT/{obs}p.fits.fz','CIRCLE':f'{ra} {de} 0.012'},timeout=120,headers=H)
                if r.status_code==200 and r.content[:6]==b'SIMPLE': open(fn,'wb').write(r.content); break
                if r.status_code in(400,403,404,204): return a+[r.status_code]
            except Exception as e: time.sleep(3*(k+1))
        else: return a+[-1]
    return a+[200]
def apert(d,x,y,r1,r2,r3):
    yy,xx=np.mgrid[:d.shape[0],:d.shape[1]]; R=np.hypot(xx-x,yy-y); k=(R>r2)&(R<r3)&np.isfinite(d)
    if k.sum()<30: return None
    b=d[k]; m=np.median(b); s=1.4826*np.median(abs(b-m)); q=b[abs(b-m)<3*s]; m=np.median(q); s=q.std()
    # круг с дробными долями пикселей (5x5)
    i=(R<r1+1.5); w=np.zeros(d.shape); u=(np.arange(5)-2)/5
    for dx in u:
        for dy in u: w+=(np.hypot(xx+dx-x,yy+dy-y)<r1)/25
    if not np.isfinite(d[w>0]).all() or w.sum()<.95*np.pi*r1**2: return None
    F=((d-m)*w).sum(); return F,s*np.sqrt((w**2).sum())*1.15,m,s,w.sum()
def merit(a):
    nn,obs,ins,f,mjd,v,st=a; ra,de=M[str(nn)]; fn=f'{O}/{nn}_{obs}.fits'; out=[]
    if st!=200: return []
    try: h=fits.open(fn)
    except Exception: return []
    for e in h:
        if e.data is None or e.data.ndim not in(2,3): continue
        D=[e.data] if e.data.ndim==2 else list(e.data); hd=e.header
        try: wc=WCS(hd).celestial
        except Exception: continue
        x,y=wc.all_world2pix(ra,de,0); px=np.sqrt(abs(np.linalg.det(wc.pixel_scale_matrix)))*3600
        for j,d in enumerate(D):
            d=d.astype(float); d[d<=0]=np.nan if (d<=0).mean()<.5 else d[d<=0]
            if not(8<x<d.shape[1]-8 and 8<y<d.shape[0]-8): continue
            g=lambda k,z=None: next((hd[q] for q in (k,) if q in hd),h[0].header.get(k,z))
            et=float(g('EXPTIME',1)); iq=float(g('IQFINAL',0) or 0) or float(g('IQMEASUR',.8) or .8)
            r=apert(d,float(x),float(y),1.0/px,3.5/px,9/px)
            if r is None: continue
            zp=g('PHOT_C') or g('PHOTZP'); kx=float(g('PHOT_K',0) or 0); am=float(g('AIRMASS',1) or 1)
            out.append([nn,obs,ins,f,mjd,v,j,et,iq,round(px,4),r[0],r[1],r[2],r[3],zp,kx,am,g('MAGZP'),g('FLXSCALE'),g('FILTER')])
    return out
t=time.time()
with ThreadPoolExecutor(4) as p: A=list(p.map(vzyat,L))
print(len(A),{s:sum(a[-1]==s for a in A) for s in set(a[-1] for a in A)},round(time.time()-t),flush=True)
with open(O+'.csv','w') as q:
    w=csv.writer(q); w.writerow('nn obs ins f mjd v j et iq px F eF fon sf zp kx am magzp flx filt'.split()); n=0
    for a in A:
        try:
            for r in merit(a): w.writerow(r); n+=1
        except Exception as e: print(a,repr(e)[:150],flush=True)
print('KONEC',n,flush=True)
