# №295 «Povtor»: signal, kotoryy povtoryaet sam sebya. Avtokorrelyatsiya napryazheniya iz otkrytyh spektrov moschnosti (0000.h5)
# versiya d: krome sobytiy po kanalam kopit summu po kanalam (shirokaya peredacha): sum20_<id>.npy, float16, 6 x 524288, (PP-2nt)/sqrt(4nt), srez 6 sigma
# zapusk: python3 povtor295.py spisok.json papka protsessov nitey [kanaly: vse | polosa f1-f2,f3-f4]
import os,sys,json,time,struct,threading,numpy as np,requests,h5py,hdf5plugin,concurrent.futures as cf,multiprocessing as mp
import scipy.fft as sfft
UA={'User-Agent':'python-requests (citizen astronomy research)'}; N=1<<20
MASH=[20,17,14]; MINM={20:30,17:6,14:4}
_S=threading.local()
def get(url,a,n,pop=6):
    if not hasattr(_S,'s'): _S.s=requests.Session(); _S.s.headers.update(UA)
    for k in range(pop):
        try:
            r=_S.s.get(url,headers={'Range':'bytes=%d-%d'%(a,a+n-1)},timeout=90)
            if r.status_code==206 and len(r.content)==n: return r.content
            if r.status_code==404: return None
        except Exception: pass
        time.sleep(1+2*k)
    return None
def indeks(url):
    # derevo kuskov HDF5 (B-tree v1) razbirayem sami: vse uzly odnim zalpom
    url=url.replace('.0002.h5','.0000.h5'); g=get(url,0,1<<20)
    if g is None: return None
    import io
    try: h=h5py.File(io.BytesIO(g+b'\0'),'r')
    except Exception: h=None
    if h is None:
        class F(io.BytesIO): pass
    r=requests.get(url,headers={**UA,'Range':'bytes=0-7'},timeout=60); size=int(r.headers['Content-Range'].split('/')[1])
    class V(io.RawIOBase):
        def __init__(s): s.p=0
        def seekable(s): return True
        def readable(s): return True
        def tell(s): return s.p
        def seek(s,o,w=0): s.p=o if w==0 else (s.p+o if w==1 else size+o); return s.p
        def readinto(s,b):
            n=min(len(b),size-s.p); 
            if s.p+n<=len(g): x=g[s.p:s.p+n]
            else: x=get(url,s.p,n)
            b[:n]=x; s.p+=n; return n
    h=h5py.File(V(),'r'); d=h['data']; at={k:d.attrs[k] for k in ('fch1','foff','tsamp')}; sh=d.shape; ch=d.chunks; h.close()
    if ch[2]!=N or ch[0]!=1: return None
    dl=24+65*40+64*8; nt=sh[0]; nc=-(-sh[2]//N); I=np.zeros((nt,nc,2),np.int64)
    def uzel(b):
        assert b[:4]==b'TREE' and b[4]==1; lev=b[5]; m=struct.unpack('<H',b[6:8])[0]; o=24; E=[]
        for i in range(m):
            sz,mask=struct.unpack('<II',b[o:o+8]); of=struct.unpack('<4Q',b[o+8:o+40]); ad=struct.unpack('<Q',b[o+40:o+48])[0]; E.append((sz,of,ad)); o+=48
        return lev,E
    k=0; kor=None
    while True:
        k=g.find(b'TREE\x01',k)
        if k<0: break
        if kor is None or g[k+5]>g[kor+5]: kor=k
        k+=5
    if kor is None: return None
    U=[uzel(g[kor:kor+dl])]
    while U and U[0][0]>0:
        A=[e[2] for u in U for e in u[1]]
        with cf.ThreadPoolExecutor(12) as ex: B=list(ex.map(lambda a: g[a:a+dl] if a+dl<=len(g) else get(url,a,min(dl,size-a)),A))
        U=[uzel(b) for b in B]
    for lev,E in U:
        for sz,of,ad in E: I[of[0],of[2]//N]=(ad,sz)
    if (I[:,:sh[2]//N,1]==0).any(): return None
    return dict(url=url,fch1=float(at['fch1']),foff=float(at['foff']),tsamp=float(at['tsamp']),nt=nt,nc=nc,nchan=int(sh[2]),I=I)
def raspak(b):
    if b is None: return None
    f=h5py.File('x%d'%os.getpid(),'w',driver='core',backing_store=False); ds=f.create_dataset('d',(1,1,N),dtype='<f4',chunks=(1,1,N),**hdf5plugin.Bitshuffle(nelems=0,cname='lz4')); ds.id.write_direct_chunk((0,0,0),b); x=ds[0,0]; f.close(); return x
def vyrovn(x,Tm,dc,klip=4.0):
    y=x/Tm; m=np.median(y.reshape(16,-1)[:,::8],1)
    if not np.all(m>0): return None
    g=np.interp(np.arange(0,N,256)+128,np.arange(16)*65536+32768,m).astype(np.float32); y=(y.reshape(-1,256)/g[:,None]).ravel()-1
    z=y[::16]; md=np.median(z); s=1.4826*np.median(abs(z-md)); np.clip(y-md,-klip*s,klip*s,out=y)
    for i in dc: y[max(0,i-3):i+4]=0
    y-=y.mean(); return y
def szhat(Y,mk):
    L=1<<mk; k=N//L; O=np.empty((Y.shape[0],Y.shape[1],k*(L//2)),np.complex64)
    for s in range(Y.shape[0]):
        for t in range(Y.shape[1]):
            y=Y[s,t].reshape(k,L); r=sfft.rfft(y,axis=1)[:,:L//2]; O[s,t]=(r/(y.std(1)[:,None]*np.sqrt(L/2)+1e-12)).ravel()
    return O
def kandidaty(R,PP,mk,znak,por=45.,minD=6.,maks=25):
    ns,nt,M=R.shape; L=1<<mk; on=[znak,znak+2,znak+4]; of=[1-znak,3-znak,5-znak]
    Pon=PP[on].sum(0); lag=np.arange(M)%(L//2); por0=2*3*nt+2.3*np.sqrt(4*3*nt); J=np.where((Pon>por0)&(lag>=MINM[mk]))[0]
    if len(J)==0: return [],0,0
    if len(J)>N//8: J=J[np.argsort(-Pon[J])[:N//8]]
    O=[]; nr=0
    for b in range(0,len(J),40000):
        j=J[b:b+40000]; Z=np.abs(sfft.fft(R[:,:,j],n=32,axis=1))**2/nt; Z=np.maximum(np.maximum(Z,np.roll(Z,1,1)),np.roll(Z,-1,1)); So=Z[on].sum(0); f=So.argmax(0); i=np.arange(len(j)); D=Z[:,f,i]; Sm=So[f,i]; mn=D[on].min(0); ofm=Z[of].max(1).max(0); xor=(Sm>por)&(mn>minD); chist=ofm<np.maximum(18.,.05*Sm/3); nr+=int((xor&~chist).sum()); w=np.where(xor&chist)[0]
        for a in w: O.append((float(Sm[a]),int(j[a])//(L//2),int(j[a])%(L//2),int(f[a]),[round(float(v),1) for v in D[:,a]],round(float(ofm[a]),1)))
    O.sort(reverse=True); return O[:maks],len(O),nr
TT={}; TMP='/dev/shm/p295'
def summa(i,pap):
    # summa po kanalam seansa: vse, bloki po 4 gruppy, otdel'nye gruppy (~12 MGc); T=(ON-OFF)/sqrt(6 n)
    import glob
    F=sorted(glob.glob('%s/%d_*.npy'%(TMP,i)),key=lambda f:int(f.split('_')[-1][:-4])); A=[np.load(f).astype(np.float32) for f in F]; c0=[int(f.split('_')[-1][:-4]) for f in F]; [os.remove(f) for f in F]; W=[]; zn=np.array([1,-1,1,-1,1,-1],np.float32)[:,None]
    def T(q,sh,nm):
        t=(q*zn).sum(0); t[:3000]=0; s=1.4826*np.median(abs(t[3000:]-np.median(t[3000:]))); t=(t-np.median(t[3000:]))/s; j=np.where(abs(t)>5.3)[0]; j=j[np.argsort(-abs(t[j]))][:20]
        for a in j: W.append((nm,int(a),round(float(t[a]),2),[round(float(v),1) for v in q[:,a]],round(float(s),2)))
    if not A: return []
    V=np.sum(A,0); np.save('%s/sum20_%d.npy'%(pap,i),V.astype(np.float16)); T(V,0,'vse')
    for a in range(0,len(A),4): T(np.sum(A[a:a+4],0),0,'b%d'%c0[a])
    for a in range(len(A)): T(A[a],0,'g%d'%c0[a])
    return W
def odin_kanal(z,B,c,podl=None):
    # B – 6*nt kuskov (szhatye bayty) odnogo kanala
    nt=z['nt']; foff=z['foff']; ncf=int(round(2.9296875/abs(foff)))
    if ncf not in TT: TT[ncf]=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'shabl_%d.npy'%ncf))
    idx=(c*N+np.arange(N))%ncf; Tm=TT[ncf][idx]; dc=np.where(idx==ncf//2)[0]; f0=z['fch1']+foff*(c+.5)*N; out=dict(id=z['id'],c=int(c),f=round(f0,3),sob=[])
    if any(b is None for b in B): out['osh']='net kuska'; return out
    Y=np.zeros((6,nt,N),np.float32)
    for k,b in enumerate(B):
        s,t=divmod(k,nt); x=raspak(b)
        if podl is not None: x=podl(x,s,t)
        y=vyrovn(x,Tm,dc)
        if y is None: out['osh']='pusto'; return out
        Y[s,t]=y
    for mk in MASH:
        R=szhat(Y,mk); PP=(R.real**2+R.imag**2).sum(1)
        if mk==20: out['_s']=np.minimum((PP-2*nt)/np.sqrt(4*nt),6.).astype(np.float32)
        for zn in (0,1):
            O,n,nr=kandidaty(R,PP,mk,zn); out['n%d_%d'%(mk,zn)]=(n,nr)
            for S,sub,m,fi,D,ofm in O: out['sob'].append((zn,mk,sub,m,round(m/(abs(foff)*1e6*(1<<mk))*1e3,6),fi,round(S,1),D,ofm))
        del R,PP
    return out
def gruppa(z):
    # neskolko sosednih kuskov odnim zaprosom
    t0=time.time(); nt=z['nt']; m=len(z['c'])
    def skach(a):
        s,t=a; I=z['I'][s][t]; a0=I[0][0]; a1=I[-1][0]+I[-1][1]
        if a1-a0>80_000_000 or a1<a0: return [get(z['url'][s],int(x[0]),int(x[1])) for x in I]
        b=get(z['url'][s],int(a0),int(a1-a0)); return [None]*m if b is None else [b[x[0]-a0:x[0]-a0+x[1]] for x in I]
    with cf.ThreadPoolExecutor(z['nit']) as ex: BB=list(ex.map(skach,[(s,t) for s in range(6) for t in range(nt)]))
    t1=time.time(); O=[]
    for i,c in enumerate(z['c']):
        try: O.append(odin_kanal(z,[b[i] for b in BB],c))
        except Exception as e: O.append(dict(id=z['id'],c=int(c),f=0,sob=[],osh=repr(e)[:80]))
    sm=None; k=[]
    for x in O:
        q=x.pop('_s',None)
        if q is not None: sm=q if sm is None else sm+q; k.append(x['c'])
    if sm is not None: os.makedirs(TMP,exist_ok=True); np.save('%s/%d_%d.npy'%(TMP,z['id'],z['c'][0]),sm.astype(np.float16)); O[0]['ns']=len(k)
    O[0]['t']=(round(t1-t0,1),round(time.time()-t1,1)); return O
def zadachi(s,Q,kan,nit,skl=4):
    nt=min(q['nt'] for q in Q); nk=min(q['nchan']//N for q in Q); C=[]
    for c in range(nk):
        f=Q[0]['fch1']+Q[0]['foff']*(c+.5)*N
        if kan is None or any(a<=f<=b for a,b in kan): C.append(c)
    G=[]
    for c in C:
        if G and len(G[-1])<skl and G[-1][-1]==c-1: G[-1].append(c)
        else: G.append([c])
    return [dict(id=s['id'],c=g,fch1=Q[0]['fch1'],foff=Q[0]['foff'],nt=nt,nit=nit,url=[q['url'] for q in Q],I=[q['I'][:nt,g[0]:g[-1]+1].tolist() for q in Q]) for g in G]
if __name__=='__main__':
    sp=json.load(open(sys.argv[1])); pap=sys.argv[2]; os.makedirs(pap,exist_ok=True); npr=int(sys.argv[3]); nit=int(sys.argv[4]); kan=None
    if len(sys.argv)>5 and sys.argv[5]!='vse': kan=[tuple(map(float,x.split('-'))) for x in sys.argv[5].split(',')]
    log=lambda *a: print(time.strftime('%H:%M:%S',time.gmtime()),*a,flush=True); T0=time.time(); gb=0
    def ind6(s):
        with cf.ThreadPoolExecutor(6) as ex: return list(ex.map(lambda u: ind1(u),s['url']))
    def ind1(u):
        for k in range(3):
            try: return indeks(u)
            except Exception as e: er=repr(e); time.sleep(2)
        return None
    ost=[s for s in sp if not os.path.exists('%s/%d.jsonl'%(pap,s['id']))]
    if len(sys.argv)>6 and sys.argv[6]=='konets': ost=ost[::-1]
    sem=threading.BoundedSemaphore(npr+4); ZH={}; NG={}; QQ={}; T1={}; stop=pap+'/STOP'
    def gen():
        with cf.ThreadPoolExecutor(2) as ex1:
            bud=[ex1.submit(ind6,s) for s in ost[:2]]
            for i,s in enumerate(ost):
                if os.path.exists(stop): return
                Q=bud.pop(0).result()
                if i+2<len(ost): bud.append(ex1.submit(ind6,ost[i+2]))
                if os.path.exists('%s/%d.jsonl'%(pap,s['id'])): continue
                if any(q is None for q in Q) or len({(q['foff'],q['fch1']) for q in Q})>1:
                    log(s['cel'],s['id'],'NET INDEKSA',[None if q is None else (q['nt'],q['nchan'],q['foff']) for q in Q]); open('%s/%d.jsonl'%(pap,s['id']),'w').write(json.dumps(dict(id=s['id'],osh='indeks'))+'\n'); continue
                Z=zadachi(s,Q,kan,nit); NG[s['id']]=len(Z); QQ[s['id']]=dict(id=s['id'],cel=s['cel'],pc=s.get('pc'),fch1=Q[0]['fch1'],foff=Q[0]['foff'],nt=min(q['nt'] for q in Q)); ZH[s['id']]=[]; T1[s['id']]=time.time(); QQ[s['id']]['gb']=sum(int(w[1]) for z in Z for q in z['I'] for v in q for w in v)/1e9
                for z in Z: sem.acquire(); yield z
    n=0
    with mp.get_context('fork').Pool(npr,maxtasksperchild=20) as P:
        for r in P.imap_unordered(gruppa,gen(),chunksize=1):
            sem.release(); i=r[0]['id']; ZH[i].append(r)
            if len(ZH[i])<NG[i]: continue
            R=sorted([x for y in ZH.pop(i) for x in y],key=lambda x:x['c']); h=QQ.pop(i); h['shir']=summa(i,pap); n+=1; gb+=h['gb']; h['nk']=len(R)
            with open('%s/%d.tmp'%(pap,i),'w') as f:
                f.write(json.dumps(h)+'\n')
                for x in R: f.write(json.dumps(x)+'\n')
            os.replace('%s/%d.tmp'%(pap,i),'%s/%d.jsonl'%(pap,i)); tk=[x['t'] for x in R if 't' in x]
            log(n,'iz',len(ost),h['cel'],i,h['pc'],'pk %.0f MGc'%h['fch1'],'kanalov',len(R),'osh',sum('osh' in x for x in R),'sob ON/OFF',sum(e[0]==0 for x in R for e in x['sob']),sum(e[0]==1 for x in R for e in x['sob']),'sek %.0f'%(time.time()-T1.pop(i)),'kach %.1f schet %.1f'%tuple(np.mean(tk,0)) if tk else '','GB %.0f'%gb,'%.0f MB/s'%(gb*1e3/(time.time()-T0)),'ostalos ch %.1f'%((time.time()-T0)/n*(len(ost)-n)/3600))
