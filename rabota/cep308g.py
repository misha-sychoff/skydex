# N308 cep' na videokarte: python3 cep308g.py <spisok.parquet> <vyhod> <edinic odnovremenno> <dolya k/n> <soedinenij na edinicu>
import os,sys,json,time,queue,threading,numpy as np,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import luch,luch_gpu as G,cep308
VY=sys.argv[2]; NZ=int(sys.argv[3]); POT=int(sys.argv[5]); os.makedirs(VY+'/S',exist_ok=True); fj=VY+'/sob.jsonl'; gt=set()
if os.path.exists(fj):
    for l in open(fj):
        try: d=json.loads(l); gt.add(d['kl']) if d.get('ev') is not None or d['inf'].get('luchej') is not None else None
        except Exception: pass
T=pd.read_parquet(sys.argv[1]).sort_values(['ord','kl','uz']); k,n=map(int,sys.argv[4].split('/')); Gr=[(kl,[(r.uz,float(r.ra),float(r.dec),r.url) for r in g.itertuples()]) for kl,g in T.groupby('kl',sort=False)]; N=len(Gr); Gr=[g for i,g in enumerate(Gr) if i%n==k and g[0] not in gt]; print('edinic',N,'mne',len(Gr),flush=True)
Q=queue.Queue(maxsize=2); it=iter(Gr); zam=threading.Lock()
def grz():
    while True:
        with zam: g=next(it,None)
        if g is None: Q.put(None); return
        try: Q.put((g,)+G.skach(g[1],POT))
        except Exception as e: Q.put((g,None,repr(e)[:200]))
for _ in range(NZ): threading.Thread(target=grz,daemon=True).start()
F=open(fj,'a'); t0=time.time(); i=ne=kon=0
while kon<NZ:
    z=Q.get()
    if z is None: kon+=1; continue
    (kl,L),R,tk=z; t1=time.time()
    try:
        ev,inf,s=G.schet(L,R,cep308.fals(kl)) if R is not None else (None,dict(osh=tk),None)
        if s is not None: np.save(f'{VY}/S/{kl}.npy',np.clip(np.round(s*20000),-32000,32000).astype(np.int16))
        inf['kach']=tk
    except Exception as e: ev,inf=None,dict(osh=repr(e)[:300])
    o=dict(kl=kl,ev=ev,inf=inf,t=round(time.time()-t1,1)); F.write(json.dumps(o)+'\n'); F.flush(); i+=1; ne+=len(ev or []); del R,z
    if i%10==0 or i<4 or i==len(Gr): print(time.strftime('%H:%M:%S',time.gmtime()),i,'iz',len(Gr),'sobytij',ne,kl,'schet',o['t'],inf.get('kach'),inf.get('nrm'),inf.get('psk'),inf.get('osh',''),'ostalos ch %.1f'%((time.time()-t0)/i*(len(Gr)-i)/3600),flush=True)
print('KONEC',flush=True)
