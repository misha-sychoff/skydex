# N343 prov343.py : odinochnye provaly postoyannyh zvezd. python3 prov343.py karta nev/vse.pkl prov.pkl : k provalam iz nev343 dobavlyaet spokojstvie vne okna
import sys,os,pickle,numpy as np,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import nevozm343 as NV
def vne(s,i,gl):
    w=s.w[i]; f=s.f[i]; T=np.maximum(s.V['Tb'][i].astype(float)[s.b],0); ok=(w>0)&(T>0); win=(s.t>=s.V['t0'][i]-.01)&(s.t<=s.V['t1'][i]+.01); e=np.sqrt(1/np.maximum(w,1e-9)**2+(.04*T)**2); gl=abs(gl) if gl<0 else gl; inf=ok&(e<.35*gl*T); a=inf&~win; b=inf&win
    if a.sum()<6 or b.sum()<2: return dict(nv=int(a.sum()),nw=int(b.sum()))
    z=f/e; y=f/np.maximum(T,1e-9); med=np.median(y[a]); n=np.floor(s.t-.1); return dict(nv=int(a.sum()),nw=int(b.sum()),rv=float(np.sqrt(np.mean(np.clip(z[a],-9,9)**2))),sv=float(1.48*np.median(np.abs(y[a]-med))),gv=float(y[a].min()),hv=float(y[a].max()),dv=float((np.abs(y[a])>.4*gl).mean()),dw=float((np.abs(y[b])>.6*gl).mean()),npw=int(len(set(s.b[b]))),nnw=int(len(set(n[b]))),npol_=int(len(set(s.g[b]))),d2=float(-np.median(y[b])),s2=float(1.48*np.median(np.abs(y[b]-np.median(y[b])))))
if __name__=='__main__':
    from multiprocessing import get_context
    G=pickle.load(open(sys.argv[2],'rb')); L=[(c,r['prov']) for c,r in G.items() if 'osh' not in r and r['prov']]
    def d(a):
        c,p=a; s=NV.Kusok(f'{sys.argv[1]}/{c}.npz'); return [dict(c=c,id=f"{c}_p{x['i']}",**x,**vne(s,x['i'],x['gl'])) for x in p]
    with get_context('fork').Pool(4) as q: R=[x for y in q.imap_unordered(d,L,chunksize=4) for x in y]
    W=pd.DataFrame(R); W.to_pickle(sys.argv[3]); k=(W.dv<.06)&(W.dw>.7)&(W.nnw>=2); print(len(W),'spokojny vne okna i nizko v okne:',int(k.sum()),'iz nih tri cveta i rovno:',int((k&(W.npw>=3)&(W.c2<3)).sum()))
