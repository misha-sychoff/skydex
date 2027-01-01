# N320 prover320.py : dlya kazhdogo kandidata nahodit drugie snimki NAC togo zhe mesta, beret po odnomu kusku polosy, sovmeshchaet s paroj i risuet ryad "do ... posle"
import os,sys,time,json,io,base64,numpy as np,pandas as pd,cv2,threading
import paraL3 as P3; from paraL3 import strip,okno,RM
P3.ZAM=threading.Lock(); P3.PAUZA=float(os.environ.get('PAUZA','2.6'))
POL=dict(ULa='UPPER_LEFT_LATITUDE',ULo='UPPER_LEFT_LONGITUDE',URa='UPPER_RIGHT_LATITUDE',URo='UPPER_RIGHT_LONGITUDE',LLa='LOWER_LEFT_LATITUDE',LLo='LOWER_LEFT_LONGITUDE',LRa='LOWER_RIGHT_LATITUDE',LRo='LOWER_RIGHT_LONGITUDE',CLa='CENTER_LATITUDE',CLo='CENTER_LONGITUDE',res='RESOLUTION',pw='SCALED_PIXEL_WIDTH',put='put',inc='INCIDENCE_ANGLE',em='EMISSION_ANGLE',cc='MODE_COMPRESSION',nl='IMAGE_LINES',ns='LINE_SAMPLES',pid='pid',t='t',az='SUB_SOLAR_AZIMUTH')
def zap(r): return {k:r[v] for k,v in POL.items() if v in r}
def mesto(r,lon,lat):
    """gde tochka na snimke: stolbec, liniya"""
    n,w=r['nl'],r['ns']; la,lo=np.radians(r['CLa']),np.radians(r['CLo']); c=np.cos(la); dl=lambda a,b:(a-b+180)%360-180
    V=np.array([(dl(r['LLo'],r['ULo'])+dl(r['LRo'],r['URo']))/2*c,(r['LLa']-r['ULa']+r['LRa']-r['URa'])/2])*np.pi/180*RM; L=np.hypot(*V); el=V/L; U=np.array([(dl(r['URo'],r['ULo'])+dl(r['LRo'],r['LLo']))/2*c,(r['URa']-r['ULa']+r['LRa']-r['LLa'])/2])*np.pi/180*RM; es=np.array([-el[1],el[0]]); es=es*np.sign(es@U); ps=r['pw'] if .3<r['pw']/max(r['res'],.01)<2.5 else r['res']
    p=np.array([np.radians(dl(lon,r['CLo']))*RM*c,np.radians(lat-r['CLa'])*RM]); return float(p@es/ps+w/2),float(p@el/(L/n)+n/2)
def drugie(Q,lon,lat):
    q=Q[(np.abs(Q.CENTER_LATITUDE-lat)<1.3)]; d=np.abs((q.CENTER_LONGITUDE-lon+180)%360-180)*np.cos(np.radians(lat)); q=q[d<.6]; O=[]
    for r in q.to_dict('records'):
        z=zap(r)
        try: s,l=mesto(z,lon,lat)
        except Exception: continue
        if 120*z['ns']/5064<s<z['ns']*(1-120/5064) and 300<l<z['nl']-300: z['s'],z['l']=s,l; O.append(z)
    return O
def okoshko(r,lon,lat,st=.8,W=900):
    """karta W x W vokrug mesta, shag st metrov"""
    R=strip(r,lat,lat,zap=W*st/2+260)
    if R is None: return None
    dx=st/np.cos(np.radians(lat)); x0=RM*np.radians(lon)-W/2*dx; Y0=RM*np.radians(lat)+W/2*st; return okno(r,R,x0,Y0,dx,st,W,W)
def fil(a):
    m=a>0; f=np.where(m,a,np.median(a[m]) if m.any() else 0).astype(np.float32); f=f/np.maximum(cv2.GaussianBlur(f,(0,0),20),1e-3)-1; return cv2.GaussianBlur(f,(0,0),1.2)
def sdvig(a,b,md=300):
    """b(y+dy,x+dx) ~ a(y,x), po seredine a 420x420"""
    fa,fb=fil(a),fil(b); H=a.shape[0]; h=210; c=H//2; t=fa[c-h:c+h,c-h:c+h]; R=cv2.matchTemplate(fb,t,cv2.TM_CCOEFF_NORMED); _,v,_,(x,y)=cv2.minMaxLoc(R); s=(v-float(np.median(R)))/(1.48*float(np.median(np.abs(R-np.median(R))))+1e-9); return y-(c-h),x-(c-h),float(v),float(s)
