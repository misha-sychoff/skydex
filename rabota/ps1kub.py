# N343 ps1kub.py : otdel'nye ekspozicii Pan-STARRS (warps) -> kub "mesto-vremya" s krupnymi pikselyami
# python3 ps1kub.py <yach.json> <papka> <nachalo> <konec> <processov> [gruppa=4]
import os; os.environ.setdefault('NUMBA_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,re,io,json,time,warnings,numpy as np,requests; warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import rice as RI
B='https://stpubdata.s3.us-east-1.amazonaws.com/'; PR='panstarrs/ps1/public/rings.v3.skycell/'
PLOHO=1|2|4|8|16|32|64|256|8192      # detektor, flat, dark, pusto, CTE, nasyshchenie, nizkoe, kosm. chastica, plohaya svertka
MYAGKO=128|512|1024|2048|16384       # burntool, luchi, prizrak, sled sputnika, srednyaya svertka
S=None; SP=None
def ses():
    global S,SP
    if S is None or SP!=os.getpid(): SP=os.getpid(); S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=4,max_retries=4)); S.headers['User-Agent']='python-requests (citizen astronomy research)'
    return S
def spisok(c,s):
    for k in range(5):
        try: t=ses().get(B,params={'list-type':'2','prefix':f'{PR}{c}/{s:03d}/','max-keys':'1000'},timeout=60).text; return [(a,int(n)) for a,n in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',t,flags=re.S)]
        except Exception: time.sleep(2*k+1)
    return []
# hranenie: znachenie/shum v shkale asinh s shagom ~0,1 shuma, int16
def szhat(x): return np.round(np.arcsinh(x/2.)*20.).astype(np.int16)
def razv(q): return np.sinh(q.astype(np.float32)/20.)*2.
def pak(a,l=3):
    import blosc2
    return blosc2.compress2(a,cparams=dict(codec=blosc2.Codec.ZSTD,clevel=l,typesize=a.dtype.itemsize,filters=[blosc2.Filter.BITSHUFFLE if a.dtype.itemsize==2 else blosc2.Filter.SHUFFLE],nthreads=1))
def rasp(b,dt,sha):
    import blosc2
    return np.frombuffer(blosc2.decompress2(b if isinstance(b,bytes) else b.tobytes()),dt).reshape(sha)
def kadr(a,syr=False):
    nom,u,g=a; t0=time.time(); i=u.split('/')[-1]
    for k in range(5):
        try:
            r=ses().get(B+u,timeout=120); r.raise_for_status(); m=ses().get(B+u.replace('.fits','.mask.fits'),timeout=120); m.raise_for_status()
            if len(r.content)!=int(r.headers['Content-Length']): raise IOError('obryv')
            break
        except Exception as e:
            if k==4: return nom,i,None,str(e)[:80]
            time.sleep(1+2*k)
    t1=time.time()
    try:
        X,V,F,C,Q,H,sh0=RI.chit_warp(r.content,m.content,g,PLOHO,MYAGKO); ok=float(np.isfinite(X).mean())
        if ok<.03: return nom,i,None,'pusto'
        mm,ss=RI.fon(X)
        if mm is None: return nom,i,None,'net fona'
        h=lambda k,d=0.: float(H.get('HIERARCH '+k,H.get(k,d)))
        X-=mm; z=X/ss; bad=~np.isfinite(z); z[bad]=0; R=np.zeros(z.shape,np.uint8); j=z>5; R[j]=np.clip((Q[j]-mm[j]/(g*g))/X[j]*255,0,255); q=szhat(z); q[bad]=-32768; k=10**(-.4*(h('FPA.ZP')-23.9))/h('EXPTIME')
        met=dict(f=re.search(r'\.wrp\.([grizy])\.',u).group(1),mjd=h('MJD-OBS'),exp=h('EXPTIME'),zp=h('FPA.ZP'),see=h('CHIP.SEEING')*.25,k=k,gain=h('CELL.GAIN'),ok=ok,fon=float(np.median(mm)),sh=float(np.median(ss)*k),am=h('AIRMASS'),pa=h('FPA.POSANGLE'),rot=h('FPA.ROTANGLE'),alt=h('FPA.ALT'),az=h('FPA.AZ'),crval=(h('CRVAL1'),h('CRVAL2')),crpix=(h('CRPIX1'),h('CRPIX2')),n=sh0,reg=str(H.get('HIERARCH FPA.COMMENT',''))[:40],im=i,sha=q.shape,mb=(len(r.content)+len(m.content))/1e6,t=(round(t1-t0,2),0))
        E=(ss*k).astype(np.float16)[::16,::16]
        if syr: return nom,i,(X*k,ss*k,V,F,C,R),met
        o=(pak(q),pak((V|(F<<4)).astype(np.uint8)),pak(C),pak(R),E); met['t']=(met['t'][0],round(time.time()-t1,2)); return nom,i,o,met
    except Exception as e: return nom,i,None,repr(e)[:90]
def zapis(nm,y,g,L,osh):
    L.sort(key=lambda a:a[1]['mjd']); ob=lambda k: np.array([np.frombuffer(a[0][k],np.uint8) for a in L]+[None],object)[:-1]
    with open(nm+'.chast','wb') as w: np.savez(w,Q=ob(0),V=ob(1),C=ob(2),R=ob(3),E=np.stack([a[0][4] for a in L]),meta=json.dumps(dict(y=y,sha=L[0][1]['sha'],g=g,kad=[a[1] for a in L],osh=osh)))
    os.replace(nm+'.chast',nm)
def chit(nm,chto='QVE',kad=None):
    d=np.load(nm,allow_pickle=True); m=json.loads(str(d['meta'])); sha=tuple(m['sha']); k=list(range(len(m['kad']))) if kad is None else list(kad); o=[]
    for c in chto:
        if c=='E': o.append(d['E'][k].astype(np.float32))
        else: D=d[c]; o.append(np.stack([rasp(D[i],np.int16 if c=='Q' else np.uint8,sha) for i in k]))
    return (*o,m)
def main():
    import multiprocessing as mp; from collections import defaultdict
    Y=json.load(open(sys.argv[1]))[int(sys.argv[3]):int(sys.argv[4])]; pap=sys.argv[2]; np_=int(sys.argv[5]); g=int(sys.argv[6]) if len(sys.argv)>6 else 4; os.makedirs(pap,exist_ok=True); t0=time.time(); gb=0.; n=0; nk=0
    Nm=[f"{pap}/{y['c']}_{y['s']:03d}.npz" for y in Y]; nado={}; D=defaultdict(list); O=defaultdict(list)
    def zad():
        for i,y in enumerate(Y):
            if os.path.exists(Nm[i]): nado[i]=0; continue
            f=[a for a,_ in spisok(y['c'],y['s']) if re.search(r'\.wrp\.[grizy]\.\d+_\d+\.fits$',a)]; nado[i]=len(f)
            for a in f: yield (i,a,g)
    with mp.get_context('fork').Pool(np_,maxtasksperchild=300) as pool:
        import threading; sem=threading.Semaphore(np_*3)
        def zs():
            for a in zad(): sem.acquire(); yield a
        for i,u,o,met in pool.imap_unordered(kadr,zs()):
            sem.release()
            if o is None: O[i].append((u,met))
            else: D[i].append((o,met)); gb+=met['mb']/1e3; nk+=1
            if nado[i] and len(D[i])+len(O[i])==nado[i]:
                n+=1
                if D[i]: zapis(Nm[i],Y[i],g,D[i],O[i])
                print(time.strftime('%H:%M:%S',time.gmtime()),n,len(Y),Y[i]['c'],Y[i]['s'],'kadrov',len(D[i]),'osh',len([1 for x in O[i] if x[1]!='pusto']),round(gb,1),'GB',round(time.time()-t0),'s',round(gb*1e3/(time.time()-t0)),'MB/s; skach/schet s',np.round(np.mean([a[1]['t'] for a in D[i]],0),2) if D[i] else '','ostalos min',round((time.time()-t0)/n*(len(Y)-n)/60),flush=True); D.pop(i); O.pop(i)
    print('KONEC',n,round(time.time()-t0),flush=True)
if __name__=='__main__': main()
