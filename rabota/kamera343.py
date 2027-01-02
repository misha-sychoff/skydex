# N343 kamera343.py : gde na kakoj kassete GPC1 lezhit tochka i ne prizrak li ona yarkoj zvezdy. Model' 60 kasset (kamera343.json) tochna do 1 pikselya.
# Pravila najdeny po dannym 2.01.2027: A) zvezda na tom zhe piksele sosednej kassety 2->3 i 5->4, stolbec yacheek 3, kopiya slabee na 5.5-8 zv.vel.; B) ta zhe kasseta, sosednyaya yachejka (608 pikselej, stolbcy 5 i 6), slabee na 6.7-7.9; V) kasseta XY14, stolbec yacheek 2: chuzhie zvezdy celikom
import os,re,json,time,threading,numpy as np,nebo343 as NB; from scipy.spatial import cKDTree
T_=os.path.dirname(os.path.abspath(__file__)); PRE='https://stpubdata.s3.us-east-1.amazonaws.com/panstarrs/ps1/public/rings.v3.skycell/'
UV=np.array([(u,v) for u in np.linspace(150,4700,7) for v in np.linspace(150,4700,7)]); f6=lambda x,y: np.stack([np.ones_like(x),x/1e3,y/1e3,x*x/1e6,x*y/1e6,y*y/1e6],1)
def xyz(r,d): r,d=np.radians(np.asarray(r,float)),np.radians(np.asarray(d,float)); return np.stack([np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)],-1)
def hms(a,ch): s=-1 if a.strip().startswith('-') else 1; p=[abs(float(x)) for x in a.split(':')]; return s*(p[0]+p[1]/60+p[2]/3600)*(15 if ch else 1)
def pix2sky(X,Y,crval,crpix): xi=-(X-crpix[0])*.25/206265; et=(Y-crpix[1])*.25/206265; D=np.radians(crval[1]); r=np.hypot(xi,et); w=np.arctan(r); de=np.arcsin(np.cos(w)*np.sin(D)+np.where(r>0,et*np.sin(w)/np.maximum(r,1e-15),0)*np.cos(D)); ra=np.radians(crval[0])+np.arctan2(xi*np.sin(w),r*np.cos(D)*np.cos(w)-et*np.sin(D)*np.sin(w)); return np.degrees(ra)%360,np.degrees(de)
def sky2tan(ra,de,r0,d0): r,d=np.radians(ra),np.radians(de); R,D=np.radians(r0),np.radians(d0); q=np.sin(D)*np.sin(d)+np.cos(D)*np.cos(d)*np.cos(r-R); return np.cos(d)*np.sin(r-R)/q*206265,(np.cos(D)*np.sin(d)-np.sin(D)*np.cos(d)*np.cos(r-R))/q*206265
class Kamera:
    def __init__(s,kat,kesh): s.K={c:(np.array(k['u']),np.array(k['v']),k['x'],k['y']) for c,k in json.load(open(T_+'/kamera343.json')).items()}; s.kat=kat; s.kesh=kesh; s.zv={}; s.zam=threading.Lock()
    def zag(s,c,im):
        a,b=c.split('_')
        for k in range(4):
            try: return NB.zagolovok(NB.ses().get(PRE+f'{a}/{b}/{im}',headers={'Range':'bytes=0-115199'},timeout=60).content)[0]
            except Exception: time.sleep(.5+k)
    def snimok(s,c,im):
        """pricel, povorot, kassety; pricel utochnen po svoim kassetam"""
        H=s.zag(c,im)
        if not H: return None
        L=[]
        for k in range(40):
            if f'SRC_{k:04d}' not in H: break
            q=lambda n: [float(x) for x in re.findall(r'[-+0-9.eE]+',H[n+f'_{k:04d}'])]; L.append((H[f'SRC_{k:04d}'],q('MPX'),q('MPY')))
        z=dict(ra=hms(H['FPA.RA'],1),de=hms(H['FPA.DEC'],0),pa=float(H['FPA.POSANGLE']),mjd=float(H['MJD-OBS']),crval=(float(H['CRVAL1']),float(H['CRVAL2'])),crpix=(float(H['CRPIX1']),float(H['CRPIX2'])),n=(int(H['ZNAXIS2']),int(H['ZNAXIS1'])),chip=L,sd=(0.,0.)); t=[]
        for ch,a,b in L:
            if ch not in s.K: continue
            M=np.linalg.inv(np.array([[a[1],a[2]],[b[1],b[2]]])); X,Y=M@np.stack([UV[:,0]-a[0],UV[:,1]-b[0]]); k=(X>0)&(X<z['n'][1])&(Y>0)&(Y<z['n'][0])
            if k.sum()>2: t.append((ch,UV[k,0],UV[k,1],*pix2sky(X[k],Y[k],z['crval'],z['crpix'])))
        if not t: return None
        for it in range(3):
            d=[]
            for ch,u,v,ra,de in t: x,y=s.kam(ra,de,z); cu,cv=s.K[ch][:2]; A=f6(x,y); J=np.linalg.inv(np.array([[cu[1],cu[2]],[cv[1],cv[2]]])/1e3); d.append((J@np.stack([A@cu-u,A@cv-v])).T)
            q=np.median(np.concatenate(d),0); z['sd']=(z['sd'][0]+q[0],z['sd'][1]+q[1])
        return z
    def kam(s,ra,de,z): x,y=sky2tan(ra,de,z['ra'],z['de']); a=np.radians(z['pa']); return x*np.cos(a)-y*np.sin(a)-z['sd'][0],x*np.sin(a)+y*np.cos(a)-z['sd'][1]
    def chip(s,z,ra,de):
        x,y=sky2tan(ra,de,*z['crval']); X=z['crpix'][0]-x/.25; Y=z['crpix'][1]+y/.25
        for ch,a,b in z['chip']:
            u=a[0]+a[1]*X+a[2]*Y; v=b[0]+b[1]*X+b[2]*Y
            if -5<u<4851 and -5<v<4873: return ch,float(u),float(v)
        return None,-1.,-1.
    def yark(s,k):
        """zvezdy Gaia yarche 16.8 v razdele k"""
        q=s.zv.get(k)
        if q is not None: return q
        with s.zam:
            q=s.zv.get(k)
            if q is not None: return q
            f=f'{s.kesh}/yr_{k[0]}_{k[1]}.npy'
            if os.path.exists(f): a=np.load(f)
            else: D=s.kat.razdel(k); j=(D['phot_g_mean_mag']>0)&(D['phot_g_mean_mag']<16.8); a=np.stack([D['ra'][j],D['dec'][j],D['phot_g_mean_mag'][j]],1); np.save(f,a)
            if len(s.zv)>40: s.zv.pop(next(iter(s.zv)))
            q=(a,cKDTree(xyz(a[:,0],a[:,1])) if len(a) else None); s.zv[k]=q; return q
    def zvezdy(s,z,ch,u,v,rad):
        """zvezdy snimka vozle pikselya (ch,u,v): du,dv,G"""
        cu,cv,x,y=s.K[ch]; A=np.array([[cu[1],cu[2]],[cv[1],cv[2]]])/1e3
        for _ in range(6): q=f6(np.array([x]),np.array([y]))[0]; d=np.linalg.solve(A,[u-q@cu,v-q@cv]); x+=d[0]; y+=d[1]
        x+=z['sd'][0]; y+=z['sd'][1]; a=np.radians(z['pa']); ra,de=pix2sky(-(x*np.cos(a)+y*np.sin(a))/.25,(-x*np.sin(a)+y*np.cos(a))/.25,(z['ra'],z['de']),(0.,0.)); o=[]
        for k in s.kat.razdely([float(ra)],[float(de)],rad*.27)[0]:
            S,T=s.yark(k)
            if T is None: continue
            j=T.query_ball_point(xyz(float(ra),float(de)),rad*.27/206265)
            if j: px,py=s.kam(S[j,0],S[j,1],z); A6=f6(px,py); o.append(np.stack([A6@cu-u,A6@cv-v,S[j,2]],1))
        return np.concatenate(o) if o else np.zeros((0,3))
    def prizrak(s,c,im,ra,de,mag):
        """'' esli chisto; bukva pravila, kasseta, piksel', zvezda-istochnik"""
        z=s.snimok(c,im)
        if z is None: return dict(prz='?')
        ch,u,v=s.chip(z,ra,de); o=dict(prz='',chip=ch or '',u=round(u,1),v=round(v,1),prG=np.nan,prR=np.nan)
        if ch is None: o['prz']='?'; return o
        if ch=='XY14' and 1200<u<1840: o['prz']='V'; return o
        st=u/608.; B=[]
        if 2.95<st<4.05: B+=[('A',f'XY{int(ch[2])+d}{ch[3]}',u,v) for d in (-1,1)]
        if 4.95<st<7.05: B+=[('B',ch,u+d,v) for d in (-608.1,608.1)]
        for p,c2,a,b in B:
            if c2 not in s.K or not -10<a<4856: continue
            q=s.zvezdy(z,c2,a,b,60.)
            for du,dv,G in q:
                r=float(np.hypot(du,dv)); pr=8+4*max(13-G,0)
                if r<pr and 4.8<mag-G<9.2 and (np.isnan(o['prR']) or r<o['prR']): o.update(prz=p,prG=float(G),prR=r)
        return o
