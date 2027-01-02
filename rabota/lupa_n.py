# N343 lupa343.py : lupa. Dlya kazhdogo kandidata berutsya kusochki otdel'nyh snimkov v polnom razreshenii (0.25"): tol'ko nuzhnye stroki fajlov.
# Proverka: tochka li eto takoj zhe shiriny, kak zvezdy etogo kadra; stoit li na odnom meste vo vseh kadrah; net li ee vne okna
# python3 lupa343.py <spisok.json> <vyhod.npz> <processov>     spisok: [{id,c,y,x,t0,t1,zn}]
import os; os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('NUMBA_NUM_THREADS','1')
import sys,re,json,time,zlib,glob,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import ps1kub as K,rice as RI
HW=24; PUT={}
def chast(u,a,b):
    for k in range(5):
        try:
            r=K.ses().get(K.B+u,headers={'Range':f'bytes={a}-{b-1}'},timeout=60)
            if r.status_code==206: return r.content
            if r.status_code==404: return None
        except Exception: pass
        time.sleep(.5+k)
    return None
def zagolovok(b):
    """slovar' kartochek vtorogo HDU i nachalo dannyh"""
    def odin(o):
        d={}
        while True:
            bl=b[o:o+2880]
            if len(bl)<2880: return None,None
            for i in range(36):
                c=bl[i*80:i*80+80].decode('latin1')
                if c[:8]=='END     ': return d,o+2880
                if '=' in c: 
                    k,v=c.split('=',1); k=k.replace('HIERARCH','').strip(); v=v.split(' /')[0].strip(); d.setdefault(k,v.strip("'").strip())
            o+=2880
    d0,o=odin(0)
    if d0 is None: return None,None
    return odin(o)
def stroki(u,r0,r1,maska=False):
    b=chast(u,0,130000)
    if b is None: return None,None
    H,o=zagolovok(b)
    while H is None and len(b)<800000:
        e=chast(u,len(b),len(b)+200000)
        if not e: return None,None
        b+=e; H,o=zagolovok(b)
    if H is None: return None,None
    w,ny,nx=int(H['NAXIS1']),int(H['NAXIS2']),int(H['ZNAXIS1']); need=o+r1*w
    if need>len(b): b+=chast(u,len(b),need) or b''
    d=np.frombuffer(b,'>i4',count=(r1-r0)*w//4,offset=o+r0*w).reshape(r1-r0,w//4).astype(np.int64); hp=o+int(H.get('THEAP',w*ny)); s=d[:,1]+hp; l=d[:,0]; a,e=int(s.min()),int((s+l).max()); q=chast(u,a,e)
    if q is None or len(q)<e-a: return None,None
    if maska:
        dt='>u2' if int(H['ZBITPIX'])==16 else '>u1'; M=np.empty((r1-r0,nx),np.uint16); n2=nx*(2 if dt=='>u2' else 1)
        for i in range(r1-r0): M[i]=np.frombuffer(zlib.decompress(q[s[i]-a:s[i]-a+l[i]],47,n2),dt)
        bz=int(float(H.get('BZERO',0))); return (M+np.uint16(bz) if bz else M),H
    A=np.empty((r1-r0,nx),np.int16); bf=np.frombuffer(q,np.uint8)
    for i in range(r1-r0):
        if RI.rice_stroka(bf,int(s[i]-a),int(l[i]),nx,A[i],RI.LZ)<0: return None,None
    bl=int(H.get('ZBLANK',H.get('BLANK',-99999))); X=A.astype(np.float32)*float(H.get('BSCALE',1))+float(H.get('BZERO',0)); X[A==bl]=np.nan; return X,H
def kusok(a):
    """vyrez kadra v mkYan, shum, maska"""
    u,Y,X,kk=a; y0,x0=Y-HW,X-HW; n=2*HW+1
    try:
        A,H=stroki(u,max(y0,0),y0+n)
        if A is None: return None
        M,_=stroki(u.replace('.fits','.mask.fits'),max(y0,0),y0+n,True)
        if M is None: return None
        x1=max(x0,0); A=A[:,x1:x0+n]; M=M[:,x1:x0+n]
        if A.shape!=(n,n): return None
        bad=(M&K.PLOHO)>0; A=np.where(bad,np.nan,A); v=np.isfinite(A)
        if v.mean()<.35: return None
        q=A[v]; m=np.median(q); s=1.4826*np.median(np.abs(q-m)); j=np.abs(q-m)<3*s; m=np.median(q[j]); s=max(1.4826*np.median(np.abs(q[j]-m)),1e-6); return ((A-m)*kk).astype(np.float32),float(s*kk),float(((M&K.MYAGKO)>0)[HW-6:HW+7,HW-6:HW+7].mean())
    except Exception: return None
def mof(fw,dy,dx,n=2*HW+1,be=3.):
    a=fw/2/np.sqrt(2**(1/be)-1); v=np.arange(n)-n//2; X,Y=np.meshgrid(v,v); p=(1+((X-dx)**2+(Y-dy)**2)/a**2)**-be; return p/(np.pi*a*a/(be-1))
SH=(.35,.5,.65,.8,.9,1.,1.1,1.25,1.5,2.,3.)
def podgon(L,fw,shir=SH,rad=12,mx=7.,zn=1,nac=(0.,0.)):
    """obshchee mesto i obshchij mnozhitel' shiriny dlya vseh kadrov; potok i fon svoi u kazhdogo"""
    c=HW; g=slice(c-rad,c+rad+1); D=[]; 
    for A,s,_ in L: a=A[g,g]; v=np.isfinite(a); D.append((np.where(v,a,0.).astype(np.float64),v/s**2))
    D_=np.array([d for d,_ in D]); W=np.array([w for _,w in D]); n=2*rad+1; best=None; RZ={}
    def chi(sh,dy,dx,polno=False):
        P=np.array([mof(f*sh,dy,dx,n) for f in fw]); sw=W.sum((1,2)); wp=(W*P).sum((1,2)); wpp=(W*P*P).sum((1,2)); wd=(W*D_).sum((1,2)); wpd=(W*P*D_).sum((1,2)); det=np.maximum(sw*wpp-wp**2,1e-30); a=(sw*wpd-wp*wd)/det; b=(wd-a*wp)/np.maximum(sw,1e-30); e=np.sqrt(sw/det); c2=(W*(D_-a[:,None,None]*P-b[:,None,None])**2).sum((1,2)); return (a,e,c2,(W>0).sum((1,2))) if polno else c2.sum()
    for sh in shir:
        y,x=nac; st=1.5; c0=chi(sh,y,x)
        while st>=.18:
            dv=False
            for dy,dx in ((st,0),(-st,0),(0,st),(0,-st)):
                if abs(y+dy)>mx or abs(x+dx)>mx: continue
                q=chi(sh,y+dy,x+dx)
                if q<c0-1e-9: c0,y,x,dv=q,y+dy,x+dx,True; break
            if not dv: st/=2
        RZ[sh]=c0
        if best is None or c0<best[0]: best=(c0,sh,y,x)
    a,e,c2,k=chi(best[1],best[2],best[3],True); a1,e1,c21,_=chi(1.,best[2],best[3],True); return dict(sh=best[1],dy=best[2],dx=best[3],d1=RZ[1.]-best[0],chi=float(c2.sum()/max(k.sum(),1)),chi0=float((W*(D_-((W*D_).sum((1,2))/np.maximum(W.sum((1,2)),1e-30))[:,None,None])**2).sum()/max(k.sum(),1)),a=a1,e=e1)
def stopka(L,fw):
    if not L: return np.zeros((2*HW+1,)*2,np.float32),0.
    S=np.zeros((2*HW+1,)*2); B=S.copy()
    for (A,s,_),f in zip(L,fw): w=1/(s*f)**2; v=np.isfinite(A); S+=np.where(v,A,0.)*w; B+=v*w
    X=np.where(B>0,S/np.maximum(B,1e-30),0.); q=X[:9].ravel(); return X.astype(np.float32),float(1.4826*np.median(np.abs(q-np.median(q))))
def odin(r):
    m=PUT[r['c']]; kd=m['kad']; g=m['g']; Y=int(round(g*r['y']+(g-1)/2)); X=int(round(g*r['x']+(g-1)/2)); t=np.array([k['mjd'] for k in kd]); f=np.array([k['f'] for k in kd]); see=np.array([k['see'] for k in kd]); v=(t>=r['t0']-.01)&(t<=r['t1']+.01); pr=K.PR+f"{m['y']['c']}/{m['y']['s']:03d}/"; I=np.flatnonzero(v); I=I[np.argsort(see[I])][:14]; J=[]; bd=set(f[I])
    for b in bd: j=np.flatnonzero((~v)&(f==b)); J+=j[np.argsort(see[j])][:max(3,int(14/len(bd)))].tolist()
    o={}
    for i in list(I)+J:
        q=kusok((pr+kd[i]['im'],Y,X,kd[i]['k']))
        if q is not None: o[int(i)]=q
    A=[i for i in I if int(i) in o]; B=[i for i in J if int(i) in o]
    if len(A)<2: return r['id'],None
    zn=r.get('zn',1); SB,sb=stopka([o[int(i)] for i in B],see[B]/.25); SA,sa=stopka([o[int(i)] for i in A],see[A]/.25); R={}
    for b in bd: j=[i for i in B if f[i]==b]; R[b]=stopka([o[int(i)] for i in j],see[j]/.25)[0] if len(j)>1 else SB
    L=[(zn*(o[int(i)][0]-R[f[i]]),float(np.hypot(o[int(i)][1],0.)),o[int(i)][2]) for i in A]; fw=see[A]/.25; p=podgon(L,fw,nac=(g*r.get('dy',0.),g*r.get('dx',0.))); p0=podgon([(zn*o[int(i)][0],)+o[int(i)][1:] for i in B],see[B]/.25,shir=(1.,),mx=0.,nac=(p['dy'],p['dx'])) if len(B)>1 else None
    # mesto po otdel'nym kadram (tol'ko gde yarko)
    ms=[]
    for l,w,a,e in zip(L,fw,p['a'],p['e']):
        if a>6*e: q=podgon([l],[w],shir=(1.,),nac=(p['dy'],p['dx'])); ms.append((q['dy'],q['dx']))
    ms=np.array(ms).reshape(-1,2); SD,sd=stopka(L,fw); z=p['a']/p['e']; return r['id'],dict(sh=p['sh'],d1=p['d1'],dy=p['dy'],dx=p['dx'],chi=p['chi'],chi0=p['chi0'],nk=len(A),nv=len(B),S=float((p['a']/p['e']**2).sum()/np.sqrt((1/p['e']**2).sum())),razb=float(np.hypot(*ms.std(0))) if len(ms)>2 else -1.,nms=len(ms),myag=float(np.mean([o[int(i)][2] for i in A])),vne=float((p0['a']/p0['e']**2).sum()/np.sqrt((1/p0['e']**2).sum())) if p0 else 0.,kad=[(round(float(t[i]),3),f[i],round(float(a),2),round(float(e),2)) for i,a,e in zip(A,p['a'],p['e'])],st=np.stack([SA,SB,SD]))
def nachalo(P):
    global PUT
    PUT=P
if __name__=='__main__':
    import multiprocessing as mp
    R=json.load(open(sys.argv[1])); t0=time.time(); P={}
    PAP=sys.argv[4] if len(sys.argv)>4 else 'karta'
    for c in sorted({r['c'] for r in R}):
        f=f'{PAP}/{c}.npz'
        if os.path.exists(f):
            m=json.loads(str(np.load(f)['meta'])); P[c]=dict(g=m['g'],y=m['y'],kad=[dict(mjd=k[0],f=k[1],see=k[3],im=i,k=kk) for k,i,kk in zip(m['kad'],m['im'],m['kk'])])
    R=[r for r in R if r['c'] in P]; O={}; ST=[]; ID=[]
    with mp.get_context('fork').Pool(int(sys.argv[3]),initializer=nachalo,initargs=(P,)) as pool:
        for n,(i,o) in enumerate(pool.imap_unordered(odin,R),1):
            if o: ST.append(o.pop('st')); ID.append(i); O[i]=o
            if n%50==0: print(time.strftime('%H:%M:%S',time.gmtime()),n,len(R),len(O),round(time.time()-t0),'s',flush=True)
    np.savez_compressed(sys.argv[2],ID=np.array(ID),ST=np.array(ST,np.float32),O=json.dumps(O,default=float)); print('KONEC',len(O),round(time.time()-t0),flush=True)
