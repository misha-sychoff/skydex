
import sys,json,numpy as np,pandas as pd; sys.path.insert(0,'/content/pks'); import post2,luch,collections
from multiprocessing import get_context
def rab(a):
    d,ii,fa,fk=a; A=np.load(fa,mmap_mode='r'); ks=json.load(open(fk)); fr,mk=luch.maska({'fch1':1515.5,'foff':-0.00341796875,'nchans':45056}); T=post2.den([ks[i] for i in ii],np.asarray(A[ii]),fr,mk); G=post2.svesti(T); return d,G
if __name__=='__main__':
    fa,fk,vy=sys.argv[1:4]; ks=json.load(open(fk)); D=collections.defaultdict(list)
    for i,k in enumerate(ks): D[k[:5]].append(i)
    J=[]
    for d,v in D.items():
        for j in range(0,len(v),70): J.append((d,v[j:j+70],fa,fk))
    O=[]
    with get_context('spawn').Pool(int(sys.argv[4])) as p:
        for d,G in p.imap_unordered(rab,J): O.append(G); print(d,len(G),flush=True)
    pd.concat(O).to_parquet(vy); print('KONEC',flush=True)
