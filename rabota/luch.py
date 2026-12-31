# N308: trinadcat' luchej Parkes. Polosa v odnom luche: postoyannaya ili vspyshka. Dve lineynye polyarizacii (XX, YY) otdel'no
import os,sys,re,time,json,struct,numpy as np,requests,warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor
UA={'User-Agent':'python-requests (citizen astronomy research)'}
NC=45056; GK=1024; SEM=None
def shapka(b):
    p=0; O={}
    def st():
        nonlocal p; n=struct.unpack('<i',b[p:p+4])[0]; p+=4; s=b[p:p+n].decode('latin1'); p+=n; return s
    assert st()=='HEADER_START'
    while True:
        k=st()
        if k=='HEADER_END': break
        if k in ('source_name','rawdatafile'): O[k]=st()
        elif k in ('az_start','za_start','src_raj','src_dej','tstart','tsamp','fch1','foff','refdm','period'): O[k]=struct.unpack('<d',b[p:p+8])[0]; p+=8
        else: O[k]=struct.unpack('<i',b[p:p+4])[0]; p+=4
    return O,p
def poluch(u,rg,ses,pop=4):
    for k in range(pop):
        try:
            r=ses.get(u,headers={**UA,'Range':'bytes='+rg},timeout=(20,120))
            if r.status_code==206: return r
            if r.status_code in (404,403): return None
        except Exception: pass
        time.sleep(3*(k+1))
    return None
def chit(u,ses=None,kus=110):
    """XX i YY odnogo lucha: massiv (2, strok, kanalov), shapka"""
    ses=ses or requests.Session(); r=poluch(u,'0-2047',ses)
    if r is None: return None,None
    try: H,h0=shapka(r.content)
    except Exception: return None,None
    tot=int(r.headers['Content-Range'].split('/')[1]); nc,ni=H['nchans'],H['nifs']
    if H['nbits']!=32 or nc!=NC or ni<2: return None,H
    st=nc*ni*4; L=nc*2*4; nt=int((tot-h0)//st); a=np.empty((nt,2,nc),np.float32)
    for k0 in range(0,nt,kus):
        ks=range(k0,min(nt,k0+kus)); r=poluch(u,','.join('%d-%d'%(h0+k*st,h0+k*st+L-1) for k in ks),ses)
        if r is None: return None,H
        c=r.content
        if len(ks)==1: a[k0]=np.frombuffer(c,'<f4').reshape(2,nc); continue
        p=0
        for k in ks:
            q=c.index(b'\r\n\r\n',p)+4; a[k]=np.frombuffer(c,'<f4',2*nc,q).reshape(2,nc); p=q+L
    return a.transpose(1,0,2),H
def bmed(x,n):
    k=max(1,n//32); m=x.shape[-1]//k; y=np.median(x[...,:m*k].reshape(x.shape[:-1]+(m,k)),-1); w=max(3,n//k)|1; h=w//2; yp=np.pad(y,[(0,0)]*(x.ndim-1)+[(h,h)],mode='edge'); s=np.lib.stride_tricks.sliding_window_view(yp,w,axis=-1); z=np.median(s,-1); xc=(np.arange(m)+.5)*k-.5; i=np.arange(x.shape[-1])
    return np.stack([np.interp(i,xc,zz) for zz in z.reshape(-1,m)]).reshape(x.shape).astype(np.float32)
def baza(a):
    m=np.median(a[::3],0); ng=a.shape[1]//GK; q=m.reshape(ng,GK); g=np.median(q[:,100:924],1); sh=np.median(q/np.maximum(g[:,None],1e-9),0); b=np.repeat(g,GK)*np.tile(sh,ng); b[b<=0]=np.median(b) if np.median(b)>0 else 1.; return b.astype(np.float32)
def norm(a):
    """odna polyarizaciya -> postoyannaya chast' (kanal), izmenchivaya (strok, kanal), v dolyah fona"""
    b=a/baza(a); ng=a.shape[1]//GK; s=b.mean(0); v=b-s; s=s/np.maximum(bmed(s[None],1025)[0],.05)-1
    v=v.reshape(a.shape[0],ng,GK); v-=np.median(v[:,:,62:962:6],2)[:,:,None]; return s.astype(np.float32),v.reshape(a.shape)
def blok(x,nt,nf,sd=0):
    T,Fq=x.shape[-2:]; x=x[...,sd:]; Fq-=sd; t=T//nt; f=Fq//nf; return x[...,:t*nt,:f*nf].reshape(x.shape[:-2]+(t,nt,f,nf)).mean((-3,-1))
def maska(H):
    f=H['fch1']+H['foff']*np.arange(H['nchans']); i=np.arange(H['nchans'])%GK; m=(i>=30)&(i<GK-30)&(np.abs(i-GK//2)>32); m&=~((f>1417.8)&(f<1423.2)); m&=(f>1230)&(f<1513); return f,m
def sg_(d,mk,niz):
    y=d[...,mk]; y=y[...,::max(1,y.shape[-1]*y.shape[-2]//200000)] if y.ndim>2 else y; m=np.median(y,(1,2)); return np.maximum(1.4826*np.median(np.abs(y-m[:,None,None]),(1,2)),niz)
def poisk(VP,H,sos,por=8.,maks=200):
    """VP (2 pol, luchej, strok, kanal): vspyshki v odnom luche -> vid, luch, MGc, kGc, t0, dt, z, z drugih 1, z drugih 2, amplituda (dolya fona), dolya XX, obshchij hod"""
    f,m=maska(H); O=[]; ts=H['tsamp']; df=abs(H['foff'])*1e3; x0=(VP[0]+VP[1])*.5; x0[:,:,~m]=0; mk0=m[None].astype(np.float32); nT=x0.shape[1]
    def razb(x,nt,nf,sd):
        C=np.median(x,0); d=x-C; mk=blok(mk0,1,nf,sd)[0]>.7; mk=mk[:d.shape[2]]; sg=sg_(d,mk,1/np.sqrt(2*df*1e3*nf*ts*nt)); Z=d/sg[:,None,None]; Z[:,:,~mk]=0
        for b,t,k in zip(*np.where(Z>por)):
            z=Z[b,t,k]; dr=np.where(~sos[b],Z[:,t,k],0.); o=np.sort(np.abs(dr))[::-1]; pl=dr.max()
            if pl>3 or pl>.1*z or o[1]>4 or abs(C[t,k])>.2*d[b,t,k]: continue
            X,Y=[float(VP[q,:,t*nt:(t+1)*nt,sd+k*nf:sd+(k+1)*nf].mean((1,2))[b]) for q in (0,1)]; O.append(('i',int(b),round(float(f[min(sd+k*nf+nf//2,NC-1)]),5),round(float(nf*df),2),round(float(t*nt*ts),1),round(float(nt*ts),1),round(float(z),1),round(float(pl),1),round(float(o[1]),1),round(float(d[b,t,k]),5),round(X/(X+Y),2) if X+Y>0 else -9.,round(float(C[t,k]),5)))
    a2=blok(x0,1,2); a4=blok(a2,1,2); razb(a4,1,4,0); razb(blok(a2,1,2,1),1,4,2); razb(blok(a4,1,8),1,32,0); razb(blok(a4,1,8,4),1,32,16)
    b4=blok(x0,4,1); razb(b4,4,1,0); b48=blok(b4,1,8); razb(b48,4,8,0); razb(blok(b4,1,8,4),4,8,4); c=blok(b4,4,1); razb(c,16,1,0); c8=blok(b48,4,1); razb(c8,16,8,0); razb(blok(c,1,8,4),16,8,4); razb(blok(c,4,1),64,1,0); razb(blok(c8,4,1),64,8,0)
    for w in (8,32):
        for sd in (0,w//2):
            razb(blok(b48,1,w,sd),4,8*w,sd*8); razb(blok(c8,1,w,sd),16,8*w,sd*8); razb(blok(c8,4,w,sd),64,8*w,sd*8)
    O.sort(key=lambda o:-o[6]); R=[]
    for o in O[:6000]:
        if any(r[1]==o[1] and abs(r[2]-o[2])<max(r[3],o[3],60.)*1e-3 and abs(r[4]-o[4])<max(r[5],o[5],20.) for r in R): continue
        R.append(o)
        if len(R)>=maks: break
    return R,len(O)
def tochka(L,pot=13,podlog=None,vern=False):
    """L: [(luch-uzel, ra, dec, url)] odnoj polosy odnogo navedeniya"""
    ses=requests.Session(); ses.mount('http://',requests.adapters.HTTPAdapter(pool_maxsize=pot)); t0=time.time()
    if SEM is not None: SEM.acquire()
    try:
        with ThreadPoolExecutor(pot) as ex: R=list(ex.map(lambda x: chit(x[3],ses),L))
    finally:
        if SEM is not None: SEM.release()
    t1=time.time(); nn=[a.shape[1] for a,H in R if a is not None]; nm=int(np.median(nn)) if nn else 0; tt=[H['tstart'] for a,H in R if a is not None]; tm=np.median(tt) if tt else 0
    ok=[k for k,(a,H) in enumerate(R) if a is not None and a.shape[1]>=max(60,.93*nm) and abs(H['tstart']-tm)*86400<.3]
    if len(ok)<8: return None,dict(luchej=len(ok),t=t1-t0)
    nt=min(R[k][0].shape[1] for k in ok); H=R[ok[0]][1]; ra=np.radians([L[k][1] for k in ok]); de=np.radians([L[k][2] for k in ok]); c=np.sin(de)[:,None]*np.sin(de)+np.cos(de)[:,None]*np.cos(de)*np.cos(ra[:,None]-ra); sos=np.degrees(np.arccos(np.clip(c,-1,1)))<.6
    vv=podlog([R[k][0] for k in ok],H,nt) if podlog else None; S=np.empty((2,len(ok),NC),np.float32); V=np.empty((2,len(ok),nt-4,NC),np.float32); fon=[]
    for j,k in enumerate(ok):
        for q in (0,1): S[q,j],V[q,j]=norm(R[k][0][q,2:nt-2])
        fon.append([round(float(np.median(R[k][0][q])),0) for q in (0,1)]); R[k]=(None,R[k][1])
    t2=time.time(); ev,no=poisk(V,H,sos); inf=dict(luchej=len(ok),nt=nt,tst=round(float(H['tstart']),6),ist=H['source_name'],fch=H['fch1'],n=no,fon=fon,uz=[L[k][0] for k in ok],kach=round(t1-t0,1),nrm=round(t2-t1,1),psk=round(time.time()-t2,1),podlog=vv); return ([(L[ok[e[1]]][0],)+e for e in ev],inf)+((S,V,H,ok,sos),)*bool(vern)
