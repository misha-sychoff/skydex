# N336 sob336.py : sobytiya (vspyshki i provaly) iz int8-krivyh Kepler; chistka massovyh mgnovenij po kanalam kamery
import numpy as np,json,os,sys,time; from numba import njit,prange,set_num_threads
O='/content/kep/'
@njit(parallel=True,cache=True)
def najti(Z,ok,pk,sb,mx):
    """Z int8 [n,nc], edinica 0.25 sigmy; sobytie: |v|>=pk, sosed togo zhe znaka >=sb; kraya i posle razryvov vyrezany. -> (chislo, [n,mx,4]: kadr, pik so znakom, shirina, sosednij)"""
    n,nc=Z.shape; K=np.zeros(n,np.int32); R=np.zeros((n,mx,4),np.int16)
    for i in prange(n):
        if not ok[i]: continue
        z=Z[i]; bad=np.zeros(nc,np.bool_); run=0
        for c in range(nc):
            if z[c]==-128: run+=1
            else:
                if run>=4:
                    for q in range(max(0,c-run-12),min(nc,c+49)): bad[q]=True
                run=0
        if run>=4:
            for q in range(max(0,nc-run-9),nc): bad[q]=True
        for q in range(12): bad[nc-1-q]=True
        for q in range(49): bad[q]=True
        c=1; k=0
        while c<nc-1:
            v=z[c]
            if v==-128 or bad[c] or abs(v)<pk: c+=1; continue
            s=1 if v>0 else -1; a=c; 
            while a>0 and z[a-1]!=-128 and z[a-1]*s>=sb: a-=1
            b=c
            while b<nc-1 and z[b+1]!=-128 and z[b+1]*s>=sb: b+=1
            m=a
            for q in range(a,b+1):
                if z[q]*s>z[m]*s: m=q
            if b-a>=1 and b-a<=40:
                if k<mx: R[i,k,0]=m; R[i,k,1]=z[m]; R[i,k,2]=b-a+1; R[i,k,3]=a
                k+=1
            c=b+3
        K[i]=k
    return K,R
def kvartal(g,GR,pk=24,sb=10,mx=60):
    m=np.load(f'{O}{g}_m.npy'); Z=np.memmap(f'{O}{g}.i8',np.int8,'r',shape=(GR[g]['n'],GR[g]['nc'])); K,R=najti(np.asarray(Z),m['ok']>0,pk,sb,mx); E=[]; ii=np.flatnonzero((K>0)&(K<=mx)); 
    n=K[ii]; idx=np.repeat(ii,n); ev=np.concatenate([R[i,:K[i]] for i in ii]) if len(ii) else np.zeros((0,4),np.int16)
    t=ev[:,0].astype(np.int32); sg=np.sign(ev[:,1]); ch=m['ch'][idx].astype(np.int32); nst=np.bincount(m['ch'][m['ok']>0],minlength=90)
    # massovye mgnoveniya: v kanale i po vsemu polyu
    nc=GR[g]['nc']; bad=np.zeros(len(t),bool)
    for s in (1,-1):
        q=sg==s; H=np.zeros((90,nc+2)); np.add.at(H,(ch[q],t[q]),1); H3=H.copy(); H3[:,1:]+=H[:,:-1]; H3[:,:-1]+=H[:,1:]; md=np.median(H3,1)[:,None]; mn=H3.mean(1)[:,None]; B=H3>np.maximum(mn+5*np.sqrt(mn+.5),5); F=H3.sum(0); BF=F>np.median(F)+8*np.sqrt(np.median(F)+1); bad[q]=B[ch[q],t[q]]|BF[t[q]]
    return dict(kic=m['kic'][idx],t=t+GR[g]['c0'],v=ev[:,1],w=ev[:,2],ch=ch,bad=bad,mnogo=np.unique(m['kic'][K>mx]),nz=int((m['ok']>0).sum()))
if __name__=='__main__':
    set_num_threads(int(sys.argv[1])); GR=json.load(open(O+'gr.json')); gg=sys.argv[2].split(',') if len(sys.argv)>2 else sorted(GR)
    for g in gg:
        t0=time.time(); d=kvartal(g,GR); np.savez_compressed(f'{O}ev_{g}.npz',**d); print(g,'zvyozd',d['nz'],'sobytij',len(d['t']),'massovyh',int(d['bad'].sum()),'vspyshek',int(((d['v']>0)&~d['bad']).sum()),'provalov',int(((d['v']<0)&~d['bad']).sum()),'slishkom mnogo',len(d['mnogo']),round(time.time()-t0),'s',flush=True)
