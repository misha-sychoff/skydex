# N336 kross2_336.py <skol'ko zvyozd> <sfx> <porog> : vse pary zvyozd Kepler na vseh sdvigah, vse piki vyshe poroga = rebra grafa (plyus) i nizhe minus poroga (kontrol'). Dal'she treugol'niki so soglasovannymi sdvigami i yadro
import numpy as np,sys,os,json,time; from multiprocessing import get_context; import svoj336 as V, kross336 as KR
O='/content/kep/'; NF=KR.NF
if __name__=='__main__':
    N=int(sys.argv[1]); sfx=sys.argv[2]; por=float(sys.argv[3]); NP=int(os.environ.get('NP','10')); t0=time.time(); gg=sorted(json.load(open(O+'gr.json'))); V.zagr(gg); fm=f'{O}mera_{sfx}.npy'
    if os.path.exists(fm): R=np.load(fm)
    else:
        with get_context('fork').Pool(NP) as p: R=np.array([r for r in p.imap_unordered(KR.mera,range(len(V.KIC)),chunksize=50) if r]); np.save(fm,R)
    q=R[(R[:,5]<.5)]; q=q[np.argsort(-q[:,3])][:N]; I=np.sort(q[:,0].astype(int)); kic=V.KIC[I]; n=len(I); print('otobrano',n,'porog struktury',round(q[-1,3],1),round(time.time()-t0),'s',flush=True)
    import cupy as cp; cp.fft.config.get_plan_cache().set_size(4); W=cp.empty((n,NF//2+1),cp.complex64)
    with get_context('fork').Pool(NP) as p:
        B=[]; a=0
        for x,w in p.imap(V.krivaya,I,chunksize=20):
            B.append(x)
            if len(B)==128: W[a:a+128]=KR.belyj(cp,cp.asarray(np.stack(B))); a+=128; B=[]
        if B: W[a:a+len(B)]=KR.belyj(cp,cp.asarray(np.stack(B)))
    print('spektry gotovy',round(W.nbytes/2**30,1),'GB',round(time.time()-t0),'s',flush=True); J=int(os.environ.get('J','512')); K=NF**.5; OP=[]; OM=[]; H=cp.zeros(80,cp.int64); t1=time.time(); npar=0; eb=cp.linspace(-10,10,81)
    def rebra(z,zn,a,i):
        m=(z*zn)>por
        if zn>0: m[:,1:-1]&=(z[:,1:-1]>=z[:,:-2])&(z[:,1:-1]>z[:,2:])
        else: m[:,1:-1]&=(z[:,1:-1]<=z[:,:-2])&(z[:,1:-1]<z[:,2:])
        m[:,:4]=False; m[:,-4:]=False; g=cp.flatnonzero(m)
        if not len(g): return None
        v=z.ravel()[g]; g=cp.asnumpy(g); return np.rec.fromarrays([np.full(len(g),i,np.int32),(g//NF+a).astype(np.int32),(g%NF).astype(np.int32),cp.asnumpy(v).astype(np.float32)],names='i,j,l,z')
    for i in range(n-1):
        for a in range(i+1,n,J):
            z=cp.fft.irfft(W[a:a+J]*cp.conj(W[i])[None],n=NF,axis=1)*K; npar+=len(z); r=rebra(z,1,a,i); 
            if r is not None: OP.append(r)
            r=rebra(z,-1,a,i)
            if r is not None: OM.append(r)
            if i%200==0: H+=cp.histogram(z[:,4:-4],bins=eb)[0]
            del z
        if i%500==0 and i: 
            p_=sum(map(len,OP)); print(time.strftime('%H:%M:%S',time.gmtime()),i,n,'par mln',round(npar/1e6,1),'reber +',p_,'-',sum(map(len,OM)),'mks na paru',round((time.time()-t1)/npar*1e6,1),'ost min',round((time.time()-t1)/npar*(n*(n-1)/2-npar)/60),flush=True)
    P=np.concatenate(OP); M=np.concatenate(OM); np.savez(f'{O}kross2_{sfx}.npz',P=P,M=M,kic=kic,H=cp.asnumpy(H)); print('KONEC',npar,len(P),len(M),round(time.time()-t0),flush=True)
