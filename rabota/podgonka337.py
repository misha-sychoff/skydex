# N337 podgonka337.py <spisok.json> <vyhod.npz> <processov> : tret'ya stupen'. Dlya kazhdogo sobytiya (sutki, klyuch, vremya) syrye otschety berutsya zanovo i profil' klyucha podgonyaetsya v treh kanalah:
# ob'yasnyaet li klyuch VES' vsplesk (chi2 ostatka), odinakovy li mnozhiteli v kanalah, shoditsya li mesto na nebe po 12 detektoram
import numpy as np,json,sys,os,time,lzma,io; from multiprocessing import get_context; import tih337 as T
O='/content/tih/'; NB=6000
def kl():
    z=np.load(io.BytesIO(lzma.decompress(open(O+'klyuchi337.npz.xz','rb').read()))); return {k:z[k] for k in z.files}
def init():
    global Z,AA,UK; Z=kl(); AA=np.r_[0,np.cumsum(Z['L'])]; r=np.radians(Z['ra']); e=np.radians(Z['de']); UK=np.nan_to_num(np.stack([np.cos(e)*np.cos(r),np.cos(e)*np.sin(r),np.sin(e)],1)); os.makedirs(T.SHM,exist_ok=True)
def sr(a,W,n):
    c=np.cumsum(a.astype(np.float64),axis=-1); c=np.concatenate([np.zeros(c.shape[:-1]+(1,)),c],-1); i=np.arange(n); return c[...,np.minimum(i+W//2+1,n)]-c[...,np.maximum(i-W//2,0)]
def fon(cnt,ex):
    n_=cnt.shape[-1]; n=cnt.astype(np.float32); m=(ex>.15).astype(np.float32); m0=m[:,None]; n=n*m0; m4=sr(m,401,n_)[:,None]+1e-3; b=sr(n,401,n_)/m4; k=np.minimum(n,b+4*np.sqrt(b)+2)*m0; m7=sr(m,391,n_)[:,None]; m15=sr(m,783,n_)[:,None]; b7=sr(k,391,n_)/(m7+1e-3); b15=sr(k,783,n_)/(m15+1e-3); good=(m7>380)&(m15>760); b=np.where(good,(4*b7-b15)/3,b7); good=good&(b>.5); b=np.maximum(b,.5); return np.clip((n-b)/np.sqrt(b),-8,40)*m0*good,b
def profil(k):
    """profil' klyucha v 3 kanalah posle togo zhe vychitaniya fona [3,NB], centr v NB//2"""
    L=int(Z['L'][k]); t=Z['T'][AA[k]:AA[k+1]].astype(np.float32)*Z['mx'][k]/127; u,s,v=np.linalg.svd(t,full_matrices=False); x=t@(v[0]*np.sign(v[0].sum()+1e-9)); c0=int(np.round((x**2*np.arange(L)).sum()/(x**2).sum())); X=np.zeros((3,NB),np.float32); a=NB//2-c0; X[:,a:a+L]=t.T; w=np.arange(NB//2+1)/NB; D=lambda W:np.sinc(W*w)/np.sinc(w); H=1-(4*D(391)-D(783))/3; return np.fft.irfft(np.fft.rfft(X,axis=1)*H,n=NB,axis=1).astype(np.float32),(a,a+L)
def zad(a):
    dd,J=a; R=[]; d,f,by=T.sutki(dd)
    if f is None: return [(j[0],None) for j in J]
    q=np.load(f); cnt=q['cnt']; ex=q['ex'].astype(np.float32); Q=q['Q']; X=q['X']; t0=float(q['t0']); os.remove(f); M=T.osi(Q)
    for (n,k,t) in J:
        b0=int((t-t0)/T.BIN); i0=b0-NB//2
        if i0<0 or i0+NB>T.NT: R.append((n,None)); continue
        z,b=fon(cnt[:,1:4,i0:i0+NB],ex[:,i0:i0+NB]); u=min(T.NU-1,b0//T.UZ); nd=T.ND@M[u].T; c=nd@UK[k]; w=np.where(c>.1,np.maximum(c,.1)**.85,0); nad=-X[u]/np.linalg.norm(X[u]); oc=float(np.degrees(np.arccos(np.clip(nad@UK[k],-1,1)))); w=w*(ex[:,i0+NB//2-50:i0+NB//2+50].mean(1)>.15); w/=np.sqrt((w**2).sum())+1e-9; y=np.einsum('d,dct->ct',w,z); x,(a,e)=profil(k); best=None
        for s in range(-10,11):
            xs=np.roll(x,s,1); g=slice(max(0,a+s-20),min(NB,e+s+20)); S=(y[:,g]*xs[:,g]).sum()/np.sqrt((xs[:,g]**2).sum())
            if best is None or S>best[0]: best=(float(S),s)
        S,s=best; xs=np.roll(x,s,1); g=slice(max(0,a+s-20),min(NB,e+s+20)); yy=y[:,g]; xx=xs[:,g]; A=float((yy*xx).sum()/(xx**2).sum()); n_=yy.size; E0=float((yy**2).sum()); E1=float(((yy-A*xx)**2).sum()); ac=(yy*xx).sum(1)/(xx**2).sum(1); ae=1/np.sqrt((xx**2).sum(1)); 
        # ogibayushchaya: ostatok tol'ko tam, gde klyuch yarok
        br=np.abs(xx).sum(0); m=br>.15*br.max(); E0b=float((yy[:,m]**2).sum()); E1b=float(((yy[:,m]-A*xx[:,m])**2).sum()); nb=int(3*m.sum())
        # detektory
        zd=(z[:,:,g]*xx[None]).sum((1,2))/np.sqrt((xx**2).sum()); rb=np.sqrt(b[:,:,NB//2].mean(1)); nn=zd*rb; sd=np.sqrt(rb**2+(.12*np.maximum(nn,0))**2)
        def chi(U): c=U@nd.T; m_=np.where(c>.1,np.maximum(c,.1)**.85,.03); aa=np.maximum((m_*nn/sd**2).sum(1)/(m_**2/sd**2).sum(1),0); return ((nn-aa[:,None]*m_)**2/sd**2).sum(1)
        ck=float(chi(UK[k][None])[0]); q_=np.where(GR@nad<np.cos(np.radians(66)),chi(GR),1e9); jb=int(q_.argmin()); ug=float(np.degrees(np.arccos(np.clip(GR[jb]@UK[k],-1,1))))
        R.append((n,dict(S=S,sdv=s,A=A,n=n_,E0=E0,E1=E1,nb=nb,E0b=E0b,E1b=E1b,ac=ac.tolist(),ae=ae.tolist(),ck=ck,c0=float(q_[jb]),ug=ug,mes=GR[jb].tolist(),oc=oc,y=y[:,NB//2-700:NB//2+700].astype(np.float16),x=(A*xs)[:,NB//2-700:NB//2+700].astype(np.float16),zd=zd.tolist())))
    return R
def fib(n): i=np.arange(n)+.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**.5)*i; return np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],1)
GR=fib(4000)
if __name__=='__main__':
    J=json.load(open(sys.argv[1])); D={}
    for n,(dd,k,t) in enumerate(J): D.setdefault(dd,[]).append((n,int(k),float(t)))
    t0=time.time(); out=[None]*len(J)
    with get_context('spawn').Pool(int(sys.argv[3]),initializer=init) as p:
        for c,r in enumerate(p.imap_unordered(zad,list(D.items())),1):
            for n,x in r: out[n]=x
            if c%50==0: print(time.strftime('%H:%M:%S',time.gmtime()),c,len(D),round(time.time()-t0),'s',flush=True)
    import pickle; pickle.dump(out,open(sys.argv[2],'wb')); print('KONEC',len(out),sum(o is not None for o in out),round(time.time()-t0),'s',flush=True)
