# N309: chyortochka izvestnoj dliny v temnovyh kadrah ShadowCam
import numpy as np,rasterio,warnings; warnings.filterwarnings('ignore')
IFOV=17.16e-6; GM=4902.800; R0=1737.4; NK=524
def vper(D,xt,bt):
    """12 bit -> 8 bit po tablice kadra"""
    D=np.asarray(D); return np.select([D<xt[0],D<xt[1],D<xt[2],D<xt[3],D<xt[4]],[D&255,D//2+bt[0],D//4+bt[1],D//8+bt[2],D//16+bt[3]],D//32+bt[4])
def tabl(xt,bt):
    bt=list(bt); bt[2]=98 if xt[0]==112 and xt[3]==320 and bt[2]==0 else bt[2]; y=vper(np.arange(4096),xt,bt); m=np.full(256,np.nan); w=np.ones(256)
    for b in range(256):
        i=np.flatnonzero(y==b)
        if len(i): m[b]=i.mean(); w[b]=i[-1]-i[0]+1
    ok=np.isfinite(m); m=np.interp(np.arange(256),np.flatnonzero(ok),m[ok]); return m.astype(np.float32),w.astype(np.float32)
def skor(h,t):
    """sdvig izobrazheniya za stroku, pikselej (h v km, t v ms)"""
    a=R0+h; vg=np.sqrt(GM/a)*R0/a; return vg*t*1e-3/(h*IFOV)
def dlina(r,obr): return 32*(1/r+1) if obr else 32*abs(1/r-1)
def syroj(f):
    with rasterio.open(f) as s: return s.read(1)
SC=np.concatenate([np.arange(k*NK+10,k*NK+522) for k in range(6)]); KAN=np.repeat(np.arange(6),512)
PR=np.array([.145,.71,.145],np.float32)
def chist(a,xt,bt):
    """-> D (strok,3072): 12-bitnye otschyoty minus stolbec minus stroka-kanal; sigma stolbca; fon stolbca; maska godnyh stolbcov"""
    m,w=tabl(xt,bt); u=a[:,SC]; D=m[u]; pl=(u==0); fon=np.median(D,0); c=D-fon; mm=c.reshape(len(c),6,512); mm=mm-np.median(mm[:,:,4:508],2)[:,:,None]; c=mm.reshape(c.shape); c[pl]=0
    k=np.clip(c,-12,12); c=c-k.mean(0); s0=np.sqrt(np.clip(c,-12,12).var(0)); bs=np.zeros(3072,bool); q0=np.repeat([np.median(s0[j*512:(j+1)*512]) for j in range(6)],512); c=c-np.clip(c,-2.5*q0,2.5*q0).mean(0); s=np.sqrt(np.clip(c,-3*q0,3*q0).var(0))*1.0065
    for j in range(6):
        z=s[j*512:(j+1)*512]; q=np.median(z); bs[j*512:(j+1)*512]=(z>1.6*q)|(z<.4*q)
    return c.astype(np.float32),np.maximum(s,.6).astype(np.float32),fon.astype(np.float32),~bs&(w[np.clip(np.round(np.interp(fon,m,np.arange(256))),0,255).astype(int)]<9)
def razl(c,s,ok):
    """privedyonnyj k shumu kadr, vybrosy srezany: chastica ne mozhet sdelat' chyortochku odna"""
    x=np.clip(c/s,-4,6); x[:,~ok]=0; return x
def profil(x):
    """svyortka poperyok s profilem tochki, na edinicu shuma"""
    y=PR[1]*x; y[:,1:]+=PR[0]*x[:,:-1]; y[:,:-1]+=PR[2]*x[:,1:]; return y/np.sqrt((PR**2).sum())
def podg(c,s,ok):
    y=profil(razl(c,s,ok)); S=np.zeros((len(c)+1,y.shape[1]),np.float32); np.cumsum(y,0,out=S[1:]); return y,S
def poisk(S,L,por=7.,maks=40):
    """vse chyortochki dliny L: spisok (stroka nachala, stolbec, z), chislo tochek vyshe poroga"""
    T=len(S)-1; L=int(round(L))
    if L>T-20 or L<4: return [],0
    Z=(S[L:]-S[:-L])/np.sqrt(L); i=np.argwhere(Z>por); O=[]
    if not len(i): return O,0
    z=Z[i[:,0],i[:,1]]; j=np.argsort(-z)[:20000]; n=len(i); i=i[j]; z=z[j]; vz=np.zeros(Z.shape,bool)
    for (a,b),q in zip(i,z):
        if vz[a,b]: continue
        vz[max(0,a-L):a+L+1,max(0,b-3):b+4]=True; O.append((int(a),int(b),float(q)))
        if len(O)>=maks: break
    return O,n
def opis(c,s,S2,L,a,b):
    """proverki pravila: rovnost', koncy, dlina po podgonke, profil' poperyok"""
    T=len(c); L=int(round(L)); S=S2[:,b].astype(np.float64); best=(-1,a,L)
    for l in range(max(3,int(.4*L)),min(T-1,int(2.2*L))+1):
        lo=max(0,a-L); hi=min(T-l,a+L)
        if hi<=lo: continue
        q=(S[lo+l:hi+l]-S[lo:hi])/np.sqrt(l); k=int(q.argmax())
        if q[k]>best[0]: best=(float(q[k]),lo+k,l)
    z,a1,l1=best; h=max(1,l1//2); u=(S[a1+h]-S[a1])/h; v=(S[a1+l1]-S[a1+l1-h])/h; w=(S[a1+l1]-S[a1])/l1; do=(S[a1]-S[max(0,a1-h)])/max(1,min(h,a1)) if a1>3 else 0.; po=(S[min(T,a1+l1+h)]-S[a1+l1])/max(1,min(h,T-a1-l1)) if a1+l1<T-3 else 0.
    seg=c[a1:a1+l1,max(0,b-5):b+6]; p=np.clip(seg,-9,max(15.,2.5*float(np.median(c[a1:a1+l1,b])))).mean(0) if b>=5 and b+6<=3072 else np.zeros(11); pk=float(p[5]); sm=float(p[4:7].sum()); dal=float(np.abs(np.concatenate([p[:3],p[8:]])).max())
    tr=[float((S[a1+(k+1)*l1//4]-S[a1+k*l1//4])/max(1,(k+1)*l1//4-k*l1//4)) for k in range(4)]; ok_=(abs(l1/L-1)<=.12+1.5/L) and min(tr)>.35*w and max(u,v)<1.6*max(min(u,v),1e-3) and max(do,po)<.3*w and .4*sm<=pk<=.9*sm and dal<.35*pk
    g=lambda x: round(float(x),2)
    return dict(z=round(z,1),a=int(a1),L=int(l1),b=int(b),am=g(sm),el=round(float(sm*l1*(23. if b<1536 else 30.))),chet=[g(q/w) for q in tr] if w>0 else [],do=g(do/w) if w>0 else 9.,po=g(po/w) if w>0 else 9.,pk=g(pk/sm) if sm>0 else 0.,dal=g(dal/pk) if pk>0 else 9.,ok=bool(ok_),max=round(float((c[a1:a1+l1,b]/s[b]).max()),1))
def podsad(a,xt,bt,r,obr,N,x0,y0,rng):
    """vvesti lampu N elektronov v syroj kadr (chisla 8 bit -> 8 bit)"""
    bt=list(bt); bt[2]=98 if xt[0]==112 and xt[3]==320 and bt[2]==0 else bt[2]; m,w=tabl(xt,bt); L=dlina(r,obr); n=int(np.ceil(L))+1; e=np.zeros(n); f=N/max(L,1.); e[:int(L)]=f; e[int(L):int(L)+1]=f*(L-int(L)); g=23. if x0<1536 else 30.; k=np.arange(-2,3); ph=rng.uniform(-.5,.5); q=np.exp(-.5*(k-ph)**2/.316); q/=q.sum(); a=a.copy()
    for j,qq in zip(k,q):
        X=int(x0+j)
        if not 0<=X<3072: continue
        cc=SC[X]; ys=np.arange(y0,min(len(a),y0+n)); d=m[a[ys,cc]]+rng.uniform(-.5,.5,len(ys))*(w[a[ys,cc]]-1)+rng.poisson(e[:len(ys)]*qq)/g; a[ys,cc]=vper(np.clip(np.round(d),0,4095).astype(int),xt,bt).astype(np.uint8)
    return a
