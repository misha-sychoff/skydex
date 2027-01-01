# N326 tish.py <papka vyhoda> <fajlov odnovremenno> : kuby MIGHTEE-HI L2 r1p0 contsub po HTTP Range -> uzkie i shirokie tochki, oba znaka
import sys,os,json,time,numpy as np,requests; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import maximum_filter,zoom
UA={'User-Agent':'python-requests (citizen astronomy research)'}; BM='https://archive-gw-1.kat.ac.za/public/repository/10.48479/jkc0-g916/data/MIGHTEE-HI_DR1_L2_r1p0/MIGHTEE-HI_DR1_COSMOS_L2_r1p0_clean_conv_contsub_'
FF=['0001-1055','1001-2055','2001-3055','3001-4055','4001-5055','5001-6055','6001-7055','7001-8055','8001-8803']; N=1200; W=(1,2,3,4,8); PER=12
def rng(u,a,b):
    for k in range(8):
        try:
            r=requests.get(u,headers=dict(UA,Range=f'bytes={a}-{b-1}'),timeout=(20,300))
            if r.status_code==206 and len(r.content)==b-a: return r.content
        except requests.RequestException: pass
        time.sleep(3*(k+1))
    raise IOError(u)
def shapka(u):
    b=rng(u,0,28800); i=0
    while True:
        c=[b[j:j+80].decode('ascii','replace') for j in range(i,i+2880,80)]
        if any(x.startswith('END     ') for x in c): break
        i+=2880
    h={}
    for j in range(0,i+2880,80):
        x=b[j:j+80].decode('ascii','replace')
        if x[8:10]=='= ': h[x[:8].strip()]=x[10:].split('/')[0].strip().strip("'").strip()
    return h,i+2880
def shum(A):
    """mestnyj shum: MAD v kvadratah 100x100, interpolyaciya; A (k,N,N)"""
    B=A.reshape(len(A),12,100,12,100).transpose(0,1,3,2,4).reshape(len(A),12,12,-1); s=1.4826*np.nanmedian(np.abs(B-np.nanmedian(B,-1,keepdims=True)),-1); return s
def rasp(s): return zoom(np.nan_to_num(s,nan=np.nanmedian(s)),100,order=1,mode='nearest',grid_mode=True)[:N,:N]
def blok(u,of,k0,k1,f0,df,out,im):
    """kanaly [k0-PER,k1+PER): schitat' piki dlya [k0,k1)"""
    a=max(0,k0-PER); b=min(NK[im],k1+PER); A=np.frombuffer(rng(u,of+a*N*N*4,of+b*N*N*4),'>f4').astype(np.float32).reshape(b-a,N,N); ok=np.isfinite(A)&(A!=0); A=np.where(ok,A,np.nan); s=shum(A); O=[]; sk=np.nanmedian(s,(1,2))
    SN=np.empty_like(A); 
    for i in range(len(A)):
        if not np.isfinite(sk[i]): SN[i]=np.nan; continue
        r=rasp(s[i]/sk[i]); SN[i]=A[i]/(r*sk[i])
    SN=np.nan_to_num(SN,nan=0.).astype(np.float32); C=np.concatenate([np.zeros((1,N,N),np.float32),np.cumsum(SN,0,dtype=np.float32)])
    np0=[(k,float(sk[k-a]),int((SN[k-a]>4.5).sum()),int((SN[k-a]<-4.5).sum())) for k in range(k0,k1)]
    for w in W:
        for i in range(max(0,k0-a),min(len(A)-w+1,k1-a)):
            m=(C[i+w]-C[i])/np.sqrt(w)
            for z in (1,-1):
                q=z*m; pk=(q>5.0)&(maximum_filter(q,9)==q)
                for y,x in zip(*np.nonzero(pk)):
                    sp=SN[max(0,i-9):i+w+9,y,x]; O.append((z,w,i+a,int(y),int(x),round(float(q[y,x]),2),[round(float(v),1) for v in sp],round(float(rasp(s[i]/sk[i])[y,x]*sk[i]) if q[y,x]>6 else 0.,7)))
    return O,np0
NK={}
def fajl(im):
    u=BM+im+'.fits'; h,of=shapka(u); NK[im]=int(h['NAXIS3']); f0=float(h['CRVAL3']); df=float(h['CDELT3']); K=40; F=open(f'{out}/{im}.jsonl','a'); got=set()
    for l in open(f'{out}/{im}.jsonl'): got.add(json.loads(l)['k0'])
    t0=time.time(); S=[k for k in range(0,NK[im],K) if k not in got]
    for n,k0 in enumerate(S):
        O,P=blok(u,of,k0,min(k0+K,NK[im]),f0,df,out,im); F.write(json.dumps(dict(k0=k0,f0=f0,df=df,O=O,P=P))+'\n'); F.flush()
        if n%4==0: print(time.strftime('%H:%M:%S'),im,k0,NK[im],'pikov',len(O),'ost min',round((time.time()-t0)/60/(n+1)*(len(S)-n-1)),flush=True)
    return im
if __name__=='__main__':
    from multiprocessing import get_context
    out=sys.argv[1]; os.makedirs(out,exist_ok=True)
    def nach(o): pass
    P=[]; 
    import subprocess
    if len(sys.argv)>3: fajl(sys.argv[3]); print('KONEC',sys.argv[3],flush=True)
    else:
        L=FF[::-1]; R=[]
        while L or R:
            R=[p for p in R if p.poll() is None]
            while L and len(R)<int(sys.argv[2]): R.append(subprocess.Popen([sys.executable,'-u',__file__,out,'1',L.pop(0)]))
            time.sleep(5)
        print('VSYO',flush=True)
