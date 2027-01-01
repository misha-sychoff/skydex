# N336 kep336.py <processov> <potokov> : ves' Kepler (dlinnaya kadenciya) -> ochishchennye krivye v int8 (edinica 0.25 sigmy), stroki po zvyozdam, stolbcy po nomeru kadra
import numpy as np,sys,os,time,json,requests,collections; from multiprocessing import get_context; from multiprocessing.pool import ThreadPool; from scipy.ndimage import median_filter
O='/content/kep/'; B='https://stpubdata.s3.amazonaws.com/kepler/public/'; UA={'User-Agent':'python-requests (citizen astronomy research)'}; KT={'D':'>f8','E':'>f4','J':'>i4','I':'>i2','K':'>i8','B':'u1'}; BAD=2|4|8|16|32|64|256|1024|4096|32768|65536; PL=25; _dt={}
def razbor(b):
    p=0; H=[]
    for e in range(2):
        h={}; end=False
        while not end:
            s=b[p:p+2880].decode('latin1')
            for i in range(0,2880,80):
                c=s[i:i+80]
                if c[:8]=='END     ': end=True; break
                if c[8:10]=='= ': v=c[10:]; h[c[:8].strip()]=(v.split("'")[1] if v.lstrip().startswith("'") else v.split('/')[0]).strip()
            p+=2880
        H.append(h)
    h=H[1]; ky=(h['TFIELDS'],h['NAXIS1'])
    if ky not in _dt: _dt[ky]=np.dtype([(h[f'TTYPE{k}'],KT[h[f'TFORM{k}'].strip()[-1]]) for k in range(1,int(h['TFIELDS'])+1)])
    return H[0],h,np.frombuffer(b,_dt[ky],int(h['NAXIS2']),p)
def krivaya(d):
    f=d['PDCSAP_FLUX'].astype(np.float32); q=d['SAP_QUALITY']; ok=np.isfinite(f)&((q&BAD)==0); n=ok.sum()
    if n<200: return None
    md=float(np.median(f[ok])); 
    if not md>0: return None
    x=f[ok]/md-1; r=x-median_filter(x,size=PL,mode='nearest'); sg=1.4826*float(np.median(np.abs(r-np.median(r)))); 
    if not sg>0: return None
    y=np.full(len(f),-128,np.int8); y[ok]=np.clip(np.round(r/sg*4),-127,127).astype(np.int8); return y,sg,md
def fajl(a):
    i,key=a
    for p in range(4):
        try:
            r=SS.get(B+key,timeout=60)
            if r.status_code==200:
                h0,h1,d=razbor(r.content); k=krivaya(d); g=key.split('-')[-1].split('_')[0]; m=MM[g]
                fl=lambda s:float(h0[s]) if h0.get(s) not in (None,'') else np.nan
                rec=(int(h0['KEPLERID']),fl('RA_OBJ'),fl('DEC_OBJ'),fl('KEPMAG'),int(h0.get('CHANNEL',0) or 0),np.nan,np.nan,0)
                if k is not None:
                    c=d['CADENCENO']; o=int(c[0])-GR[g]['c0']; 
                    if 0<=o and o+len(c)<=GR[g]['nc']: m[i,o:o+len(c)]=k[0]; rec=rec[:5]+(k[1],k[2],1)
                return g,i,rec,len(r.content)
            if r.status_code==404: return None
        except Exception as e: er=e
        time.sleep(.5+p)
    return None
def init(P):
    global SS,MM,GR,TP; SS=requests.Session(); SS.headers.update(UA); SS.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=P,max_retries=1)); GR=json.load(open(O+'gr.json')); MM={g:np.memmap(f'{O}{g}.i8',np.int8,'r+',shape=(v['n'],v['nc'])) for g,v in GR.items()}; TP=ThreadPool(P)
def pachka(L): return [x for x in TP.map(fajl,L,chunksize=4)]
DT=np.dtype([('kic','i4'),('ra','f8'),('de','f8'),('mag','f4'),('ch','u1'),('sg','f4'),('md','f4'),('ok','u1')])
if __name__=='__main__':
    NP,NT=int(sys.argv[1]),int(sys.argv[2]); lim=int(sys.argv[3]) if len(sys.argv)>3 else 0; L=[x for x in open(O+'llc.txt').read().split('\n') if x]; G=collections.defaultdict(list)
    for x in L: G[x.split('-')[-1].split('_')[0]].append(x)
    G={g:sorted(v) for g,v in G.items() if len(v)>500}; 
    if not os.path.exists(O+'gr.json'):
        GRR={}
        for g,v in sorted(G.items()):
            cs=[]
            for x in v[::max(1,len(v)//6)][:6]:
                d=razbor(requests.get(B+x,headers=UA,timeout=60).content)[2]; cs.append((int(d['CADENCENO'][0]),int(d['CADENCENO'][-1])))
            c0=min(c[0] for c in cs); c1=max(c[1] for c in cs); GRR[g]=dict(c0=c0,nc=c1-c0+1,n=len(v)); print(g,len(v),cs[:3],flush=True); m=np.memmap(f'{O}{g}.i8',np.int8,'w+',shape=(len(v),c1-c0+1)); del m
        json.dump(GRR,open(O+'gr.json','w'))
    M={g:np.zeros(len(v),DT) for g,v in G.items()}; 
    for g in G:
        if os.path.exists(f'{O}{g}_m.npy'): M[g]=np.load(f'{O}{g}_m.npy')
    J=[(i,x) for g in sorted(G) for i,x in enumerate(G[g]) if M[g]['kic'][i]==0]; J=J[:lim] if lim else J; ch=[J[a:a+NT*8] for a in range(0,len(J),NT*8)]; print('fajlov',len(J),flush=True); t0=time.time(); n=0; by=0; ts=time.time()
    with get_context('fork').Pool(NP,initializer=init,initargs=(NT,)) as p:
        for k,R in enumerate(p.imap_unordered(pachka,ch),1):
            for r in R:
                if r is None: continue
                g,i,rec,b=r; M[g][i]=rec; n+=1; by+=b
            if time.time()-ts>120:
                ts=time.time(); [np.save(f'{O}{g}_m.npy',M[g]) for g in M]; print(time.strftime('%H:%M:%S',time.gmtime()),n,len(J),round(by/1e9,1),'GB',round(n/(time.time()-t0)),'fajlov/s ost min',round((len(J)-n)/max(n,1)*(time.time()-t0)/60),flush=True)
    [np.save(f'{O}{g}_m.npy',M[g]) for g in M]; print('KONEC',n,len(J),round(time.time()-t0),'s',round(by/1e9,2),'GB',flush=True)
