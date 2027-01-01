# N321 pod321.py <spisok.parquet> <missiya> <vyhod> <processov chteniya> <processov doscheta> : chtenie -> GPU (orbita.poisk) -> doschet
import sys,os,json,time,numpy as np,pandas as pd
from multiprocessing import get_context
K=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,K); DS='/dev/shm/orb'
def chitat(r):
    import chten
    f=f"{DS}/{r['mis']}_{str(r['ob'])[:40].replace('/','_')}.npy"; t0=time.time()
    try:
        while len([x for x in os.listdir(DS) if x.endswith('.npy')])>10 or os.statvfs(DS).f_bavail*os.statvfs(DS).f_frsize<5e9: time.sleep(3)
        t,md=getattr(chten,r['mis'])(r)
        if t is None: return r,None,md
        t=t-t[0]; z=float(t[-1]); np.save(f[:-4]+'.tmp.npy',t); os.rename(f[:-4]+'.tmp.npy',f); return r,f,f'{md} {len(t)} {z:.0f}s {time.time()-t0:.0f}s'
    except Exception as e: return r,None,'OSH '+repr(e)[:150]
def dosch(a):
    import orbita as ob
    f,d=a; t=np.load(f,mmap_mode='r'); 
    try: R,Z,p=ob.doschet(np.asarray(t),d,d['tm']); d.update(rost=R,Z=Z,p=p)
    except Exception as e: d['er']=repr(e)[:80]
    return d
if __name__=='__main__':
    os.makedirs(DS,exist_ok=True); import chten,orbita as ob,cupy as cp
    from scipy.stats import gamma
    L=pd.read_parquet(sys.argv[1]); mis=sys.argv[2]; OUT=sys.argv[3]; got=set()
    if os.path.exists(OUT): got={json.loads(l)['ob'] for l in open(OUT)}
    L=L[~L.ob.astype(str).isin(got)]; L['mis']=mis; dl=L.to_dict('records'); print('nablyudenij',len(dl),flush=True); F=open(OUT,'a'); t00=time.time(); sp=get_context('spawn')
    with sp.Pool(int(sys.argv[4]),maxtasksperchild=15) as P1, sp.Pool(int(sys.argv[5])) as P2:
        for j,(r,f,md) in enumerate(P1.imap_unordered(chitat,dl,chunksize=1),1):
            q=dict(im=r['im'],ob=str(r['ob']),md=md)
            if f is not None:
                t=np.load(f); t0=time.time(); D=[]; I=[]; sp_=t[-1]; n=len(t); q.update(n=n,span=round(float(sp_)))
                plan=((512.,10),(256.,12),(128.,12)) if sp_<7e4 else ((512.,10),(256.,8),(128.,6))
                for T,J in plan:
                    try: z=ob.poisk(t,T,J,chten.MASKI[mis])
                    except Exception as e: q['er%d'%T]=repr(e)[:100]; cp.get_default_memory_pool().free_all_blocks(); continue
                    if z is None: continue
                    m=z[1]['M']/max(z[1]['ws'],1e-9)
                    for d in z[0]: d['tm']=z[1]['tm']; d['lg']=round(float(gamma.logsf(m+d['z']*np.sqrt(m),m)/np.log(10)+np.log10(z[1]['nt']*z[1]['nj']*.3)),1)
                    D+=z[0]; I.append({k:z[1][k] for k in('T','M','nt')})
                cp.get_default_memory_pool().free_all_blocks(); tg=time.time()-t0; D.sort(key=lambda d:d['lg']); U=[]
                for d in D:
                    if all(abs(d['f']-u['f'])>.1 for u in U): U.append(d)
                V=list(P2.imap(dosch,[(f,d) for d in U[:12]])); os.remove(f); V.sort(key=lambda d:-(d.get('Z') or 0)); q.update(I=I,k=V,ost=[(d['T'],d['z'],round(d['f'],3),d['lg']) for d in U[12:40]],sek=[round(tg),round(time.time()-t0)])
            F.write(json.dumps(q,default=float)+'\n'); F.flush(); b=q.get('k',[{}]); b=b[0] if b else {}
            print(time.strftime('%H:%M:%S'),j,'/',len(dl),r['im'],r['ob'],md[:70],q.get('sek'),'| Z',b.get('Z'),'f',round(b.get('p',{}).get('f',0),4),'P',round(b.get('p',{}).get('P',0)),'A ms',round(b.get('p',{}).get('A',0)*1e3,1),'z',b.get('z'),'| vtoroj Z',(q.get('k') or [{},{}])[1].get('Z') if len(q.get('k') or [])>1 else None,'ost min',round((time.time()-t00)/60/j*(len(dl)-j)),flush=True)
    print('KONEC',flush=True)
