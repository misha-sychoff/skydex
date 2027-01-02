# N343 eksp343.py : tablica ekspozicij GPC1, kotorye vstretilis' v gotovyh kuskah: odin zagolovok na ekspoziciyu. python3 eksp343.py vyhod.pkl
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,pickle,glob,time,numpy as np; D_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,D_); import kamera343 as KA,kat343 as KT
from concurrent.futures import ThreadPoolExecutor
os.makedirs(D_+'/kesh',exist_ok=True); G=KT.Kat('gaia',D_+'/kesh',8); K=KA.Kamera(G,D_+'/kesh'); V=sys.argv[1]; T=pickle.load(open(V,'rb')) if os.path.exists(V) else {}
E={}
for f in glob.glob(D_+'/karta/*.npz'):
    try: m=json.loads(str(np.load(f)['meta']))
    except Exception: continue
    for k,im in zip(m['kad'],m['im']): E.setdefault(round(k[0],5),(os.path.basename(f)[:-4],im,k[1]))
L=[(t,v) for t,v in E.items() if t not in T]; print('ekspozicij',len(E),'novyh',len(L),flush=True); t0=time.time()
def d(a):
    t,(c,im,fi)=a
    try: z=K.snimok(c,im); return t,(dict(c=c,im=im,f=fi,**{k:z[k] for k in ('ra','de','pa','mjd','sd')}) if z else None)
    except Exception as e: return t,None
with ThreadPoolExecutor(12) as p:
    for i,(t,z) in enumerate(p.map(d,L)):
        if z: T[t]=z
        if i%1000==999: print(i,len(T),round(time.time()-t0),flush=True); pickle.dump(T,open(V+'.v','wb')); os.replace(V+'.v',V)
pickle.dump(T,open(V+'.v','wb')); os.replace(V+'.v',V); print('KONEC',len(T),round(time.time()-t0))
