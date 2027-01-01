# N336 kross336.py <skol'ko zvyozd> <sfx> : vzaimnaya korrelyaciya vseh par zvyozd Kepler na vseh sdvigah (videokarta). Otbelennyj svet, linii obrezany.
# shag 1 (processor): mera strukturnosti kazhdoj krivoj; shag 2: otbor; shag 3 (karta): vse pary. Otricatel'nye vybrosy = kontrol'.
import numpy as np,sys,os,json,time; from multiprocessing import get_context; import svoj336 as V, scipy.fft as sf
O='/content/kep/'; NF=73728
def mera(k):
    x,w=V.krivaya(k); n=int(w.sum())
    if n<15000: return None
    v=float((x**2).sum()/n); r=np.array([(x[:-q]*x[q:]).sum() for q in range(1,13)])/(n*v); F=sf.rfft(x,NF); P=F.real**2+F.imag**2; m=len(P)//256; Q=P[:m*256].reshape(m,256); md=np.median(Q,1)[:,None]; lf=float(Q[Q>25*md].sum()/Q.sum()); return k,n,v,float(n*(r**2).sum()),float(r[0]),lf
def belyj(cp,X,kl=2.5,sh=256):
    F=cp.fft.rfft(X,n=NF,axis=1); P=F.real**2+F.imag**2; n=P.shape[1]//sh; md=cp.median(P[:,:n*sh].reshape(len(P),n,sh),axis=2)/.693; md=cp.maximum(md,1e-9*md.max(1,keepdims=True)); c=(cp.arange(n)+.5)*sh; q=cp.arange(P.shape[1]); i=cp.clip(((q-sh/2)//sh).astype(int),0,n-2); t=cp.clip((q-c[i])/sh,0,1)[None]; S=md[:,i]*(1-t)+md[:,i+1]*t; A=F/cp.sqrt(S); a=cp.abs(A); A*=cp.minimum(1,kl/cp.maximum(a,1e-9)); A[:,0]=0; A/=cp.sqrt((A.real**2+A.imag**2).mean(1,keepdims=True)); return A.astype(cp.complex64)
if __name__=='__main__':
    N=int(sys.argv[1]); sfx=sys.argv[2]; NP=int(os.environ.get('NP','12')); t0=time.time(); gg=sorted(json.load(open(O+'gr.json'))); V.zagr(gg); fm=f'{O}mera.npy'
    if os.path.exists(fm): R=np.load(fm)
    else:
        with get_context('fork').Pool(NP) as p: R=np.array([r for r in p.imap_unordered(mera,range(len(V.KIC)),chunksize=50) if r]); np.save(fm,R)
    print('zvyozd',len(R),'struktura procentili',np.percentile(R[:,3],[10,50,80,90,95,99]).round(1),'linij >.5:',int((R[:,5]>.5).sum()),round(time.time()-t0),'s',flush=True)
    q=R[(R[:,5]<.5)]; q=q[np.argsort(-q[:,3])][:N]; I=q[:,0].astype(int); I.sort(); kic=V.KIC[I]; print('otobrano',len(I),'porog struktury',round(q[-1,3],1),flush=True)
    import cupy as cp; cp.get_default_memory_pool().set_limit(size=int(float(os.environ.get('GB','20'))*2**30)); W=cp.empty((len(I),NF//2+1),cp.complex64)
    with get_context('fork').Pool(NP) as p:
        B=[]; a=0
        for x,w in p.imap(V.krivaya,I,chunksize=20):
            B.append(x)
            if len(B)==128: W[a:a+128]=belyj(cp,cp.asarray(np.stack(B))); a+=128; B=[]
        if B: W[a:a+len(B)]=belyj(cp,cp.asarray(np.stack(B)))
    print('spektry gotovy',W.nbytes/2**30,'GB',round(time.time()-t0),'s',flush=True); n=len(I); J=int(os.environ.get('J','768')); por=float(os.environ.get('POR','6.9')); K=NF**.5; OUT=[]; H=cp.zeros(400,cp.int64); t1=time.time(); npar=0
    for i in range(n-1):
        for a in range(i+1,n,J):
            z=cp.fft.irfft(W[a:a+J]*cp.conj(W[i])[None],n=NF,axis=1); nul=cp.maximum(z[:,:4].max(1),z[:,-3:].max(1))*K; z[:,:4]=0; z[:,-3:]=0; mx=z.max(1)*K; mn=-z.min(1)*K; g=cp.flatnonzero(((mx>por)|(mn>por))); npar+=len(mx)
            if len(g):
                jx=z[g].argmax(1); jn=z[g].argmin(1); e=cp.asnumpy(cp.stack([g.astype(cp.float64)+a,mx[g].astype(cp.float64),jx.astype(cp.float64),mn[g].astype(cp.float64),jn.astype(cp.float64),nul[g].astype(cp.float64)],1)); OUT.append(np.c_[np.full(len(e),i),e])
            del z
        if i%400==0 and i: o=np.concatenate(OUT) if OUT else np.zeros((0,7)); np.savez(f'{O}kross_{sfx}.npz',o=o,kic=kic,i=i); print(time.strftime('%H:%M:%S',time.gmtime()),i,n,'par mln',round(npar/1e6,1),'nizhe poroga',len(o),'plyus',int(((o[:,2]>por)&(o[:,6]<6)).sum()),'minus',int(((o[:,4]>por)&(o[:,6]<6)).sum()),'mks na paru',round((time.time()-t1)/npar*1e6,1),flush=True)
    o=np.concatenate(OUT) if OUT else np.zeros((0,7)); np.savez(f'{O}kross_{sfx}.npz',o=o,kic=kic,i=n); print('KONEC',npar,len(o),round(time.time()-t0),flush=True)
