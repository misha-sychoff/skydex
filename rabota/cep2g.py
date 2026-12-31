# N309 chast' 2 na videokarte: cep2g.py <spisok.parquet> <vyhod> <nitej> <soedinenij> [obratno]
import os,sys,time,hashlib,threading,queue,numpy as np,cv2,requests,pandas as pd,torch,torch.nn.functional as F
os.environ.update(GDAL_HTTP_TIMEOUT='90',GDAL_HTTP_CONNECTTIMEOUT='20',GDAL_HTTP_MAX_RETRY='4',GDAL_HTTP_RETRY_DELAY='2',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_NUM_THREADS='1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import ogni,zima,privyazka
cv2.setNumThreads(1); UA={'User-Agent':'python-requests (citizen astronomy research)'}; SB='https://pds.shadowcam.im-ldi.com'; DEV='cuda'
def adr(n,st,suf): return '%s/observation/%d/%03d/%s/%s%s'%(SB,st.year,st.dayofyear,n,n[:-1],suf)
XT=lambda q:[int(q['xterm%d'%k]) for k in range(5)]; BT=lambda q:[int(q['bterm%d'%k]) for k in range(1,6)]
KR=np.zeros(3072,bool)
for _k in range(0,3073,512): KR[max(0,_k-4):_k+4]=True
KRt=torch.from_numpy(~KR).to(DEV); K3=torch.from_numpy(zima.K3)[None,None].to(DEV); KN=zima.KN; SCt=torch.from_numpy(ogni.SC.astype(np.int64)).to(DEV); ZAM=threading.Lock()
def summ(x,k):
    p=k//2; return F.avg_pool2d(F.pad(x,(p,p,p,p),mode='reflect'),k,stride=1)*(k*k)
def maks(x,k): p=k//2; return F.max_pool2d(F.max_pool2d(x,(k,1),1,(p,0)),(1,k),1,(0,p))
def poisk(a,m,td,por,fonmax,podsad=None,B=8192):
    T=len(a); O=[]; SH=[]; TM=np.zeros((T//64+1,48),np.float32); lut=torch.from_numpy(m).to(DEV); tdt=torch.from_numpy(td).to(DEV); lu2=lut.clone(); lu2[255]=0.; MR=np.empty((T//16,192),np.float32)
    for y in range(0,T,B):
        y0=max(0,y-32); y1=min(T,y+B+32); u=torch.from_numpy(a[y0:y1]).to(DEV)[:,SCt].long(); sat=(u==255); h=(min(B,T-y))//16*16; i=y-y0
        if h:
            q=F.avg_pool2d(lu2[u[i:i+h]][None,None],16)[0,0]; b=F.max_pool2d(sat[i:i+h].float()[None,None],16)[0,0]>0; q[b]=float('nan'); MR[y//16:y//16+h//16]=q.cpu().numpy()
        if sat.float().mean()>.985: continue
        D=(lut[u]-tdt)[None,None]
        if podsad:
            for (r,c,f,sr,sc) in podsad:
                if y0+4<=r<y1-4:
                    gy=np.exp(-.5*((np.arange(-3,4)-sr)/zima.SG)**2); gx=np.exp(-.5*((np.arange(-3,4)-sc)/zima.SG)**2); p=np.outer(gy,gx); p/=p.sum(); D[0,0,r-y0-3:r-y0+4,c-3:c+4]+=torch.from_numpy((f*p).astype(np.float32)).to(DEV)
        bg=(summ(D,13)-summ(D,5))/144.; C=D-bg; D2=C.abs().clamp(max=12.)**2; s=torch.sqrt(((summ(D2,13)-summ(D2,5))/144.).clamp(min=1.6**2)); del D2
        fo=summ(D.clamp(max=200.),41)/1681.; Z=F.conv2d(C,K3,padding=1)/(s*KN); ok=(fo<fonmax)&(maks(sat.float()[None,None],61)==0)&KRt[None,None,None]
        q=ok[0,0,i:i+min(B,T-y)].float(); hh=len(q)//64*64
        if hh: TM[y//64:y//64+hh//64]=F.avg_pool2d(q[None,None,:hh],64)[0,0].cpu().numpy()
        for zn in (1,-1):
            W=Z*zn; P=ok&(W>por)&(W>=F.max_pool2d(W,5,1,2)); j=P[0,0].nonzero(); r,c=j[:,0],j[:,1]; g=(r+y0>=y)&(r+y0<y+B)&(r>=4)&(r<D.shape[2]-4)&(c>=4)&(c<3068); r,c=r[g],c[g]
            if len(r)==0: continue
            d=torch.arange(-3,4,device=DEV); st=C[0,0][(r[:,None,None]+d[None,:,None]),(c[:,None,None]+d[None,None,:])]
            o=torch.stack([torch.full_like(st[:,0,0],zn),(r+y0).float(),c.float(),Z[0,0,r,c],st[:,2:5,2:5].sum((1,2)),st[:,3,3],bg[0,0,r,c],fo[0,0,r,c],s[0,0,r,c]],1); O.append(o.cpu().numpy()); SH.append(st.half().cpu().numpy())
        del D,C,Z,fo,s,bg,ok
    return (np.concatenate(O) if O else np.zeros((0,9),np.float32)),(np.concatenate(SH) if SH else np.zeros((0,7,7),np.float16)),TM,MR
def odin(v):
    n=v['image_name']; f=os.path.join(VY,n+'.npz')
    if os.path.exists(f): return n,'est',0,0,0
    t0=time.time(); t=pd.Timestamp(v['start_time']); tf='/dev/shm/%s.tif'%n; r=None
    try:
        with SEM:
            for po in range(4):
                try:
                    r=requests.get(adr(n,t,'SE_cog.tif'),headers=UA,timeout=120)
                    if r.status_code==200: break
                except Exception: r=None
                time.sleep(3+5*po)
        if r is None or r.status_code!=200: return n,'net fajla',0,0,0
        open(tf,'wb').write(r.content); del r; t1=time.time(); a=ogni.syroj(tf); os.unlink(tf); xt=XT(v); bt=zima.bt_(xt,BT(v)); m,w=ogni.tabl(xt,bt); N=len(a)-1; jug=v['center_latitude']<0; td=zima.temn(a,m)
        h=int(hashlib.md5(n.encode()).hexdigest()[:8],16); rn=np.random.default_rng(h); pod=None
        if h%20==0: pod=[(int(rn.uniform(10,N-10)),int(rn.uniform(10,3060)),10**rn.uniform(1.0,3.2),rn.uniform(-.5,.5),rn.uniform(-.5,.5)) for _ in range(300)]
        with ZAM: O,SH,TM,MR=poisk(a,m,td,5.,6.,pod)
        t2=time.time(); P=None; er=''; f0=privyazka.geo2(v)
        try:
            P,sv=privyazka.privyazat(MR,16,f0,adr(n,t,'S_map_raw.tif'),jug,N)
            if P is None: f0=zima.geo(v); P,sv=privyazka.privyazat(MR,16,f0,adr(n,t,'S_map_raw.tif'),jug,N)
        except Exception as e: er=repr(e)[:120]
        g=P if P is not None else f0; ost=float(np.median(np.hypot(sv[:,2],sv[:,3]))) if P is not None else -1.
        xy=g(O[:,1].astype(float),O[:,2].astype(float)) if len(O) else np.zeros((0,2)); gr=np.append(np.arange(0,N,1024),N); gc=np.linspace(0,3071,7); G=g(*np.meshgrid(gr.astype(float),gc,indexing='ij'))
        np.savez_compressed(f+'.tmp.npz',O=O,SH=SH,TM=np.round(TM*255).astype(np.uint8),xy=xy.astype(np.float64),G=G.astype(np.float32),gr=gr,td=td[::512].astype(np.float32),priv=np.array([P is not None,ost]),pod=np.array(pod if pod else []),N=N,h=v['spacecraft_altitude'],tl=v['line_rate_ms']); os.replace(f+'.tmp.npz',f)
        return n,er or ('' if P is not None else 'bez privyazki'),len(O),float(TM.mean()),(round(t1-t0,1),round(t2-t1,1),round(time.time()-t2,1),round(ost,1))
    except Exception as e:
        if os.path.exists(tf): os.unlink(tf)
        return n,'osh '+repr(e)[:200],0,0,0
if __name__=='__main__':
    sp=pd.read_parquet(sys.argv[1]); VY=sys.argv[2]; NT=int(sys.argv[3]); SEM=threading.Semaphore(int(sys.argv[4])); os.makedirs(VY,exist_ok=True)
    if len(sys.argv)>5 and sys.argv[5]=='obratno': sp=sp.iloc[::-1]
    est={x[:-4] for x in os.listdir(VY) if x.endswith('.npz') and not x.endswith('.tmp.npz')}; sp=sp[~sp.image_name.isin(est)]; L=[r._asdict() for r in sp.itertuples(index=False)]; print('kadrov',len(L),flush=True)
    Q=queue.Queue(); R=queue.Queue(); [Q.put(v) for v in L]; t0=time.time(); nt=no=0; S=0.
    def rab():
        while True:
            try: v=Q.get_nowait()
            except queue.Empty: return
            R.put(odin(v))
    th=[threading.Thread(target=rab,daemon=True) for _ in range(NT)]; [x.start() for x in th]
    for j in range(1,len(L)+1):
        n,e,k,tm,sek=R.get(); no+=e not in ('','est'); nt+=k; S+=tm
        if (e and e!='est') or j%10==0: print(time.strftime('%H:%M:%S'),j,'iz',len(L),n,e,k,round(tm,2),sek,'vsego tochek',nt,'osh',no,'sr. tyomnaya dolya',round(S/j,2),'ostalos min',round((time.time()-t0)/j*(len(L)-j)/60),flush=True)
    print('KONEC',flush=True)
