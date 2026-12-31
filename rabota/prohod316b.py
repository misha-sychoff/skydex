# N316 prohod316b.py <pary.parquet> <papka plitok> <ves2.pt> <vyhod> [porog=1.5] : plitki -> poyavivsheesya (nap=1) i propavshee (nap=-1), bystryj prohod
import os,sys,time,json,glob,queue,threading; from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/content/mars'); from net316b import *; torch.backends.cudnn.benchmark=True
P=pd.read_parquet(sys.argv[1]); K={f"{r['id_a'][:-4]}__{r['id_b'][:-4]}":r for r in P.to_dict('records')}; IN=sys.argv[2]; OUT=sys.argv[4]; POR=float(sys.argv[5]) if len(sys.argv)>5 else 1.5; os.makedirs(OUT,exist_ok=True); NB=16; H=32; RM=3396190.; MAKS=6
net=Set2().to(dev); net.load_state_dict(torch.load(sys.argv[3])); net=net.eval().to(torch.bfloat16).to(memory_format=torch.channels_last); cn=torch.compile(net)
ar=torch.arange(-H,H,device=dev); yy,xx=torch.meshgrid(ar.float(),ar.float(),indexing='ij'); rr=torch.sqrt(yy**2+xx**2); G4=torch.stack(torch.meshgrid(torch.arange(T//4,device=dev)*4+1.5,torch.arange(T//4,device=dev)*4+1.5,indexing='ij'))
def vyr(X,i,y,x): X=F.pad(X,(H,H,H,H)); return X[i[:,None,None],(y[:,None,None]+ar[None,:,None]+H),(x[:,None,None]+ar[None,None,:]+H)]
def msr(X,m): return (X*m).sum((1,2))/m.sum((1,2)).clamp(min=1)
def fajl(f,q,zap):
    im='__'.join(os.path.basename(f).split('__')[:2]); r=K[im]; x0,Y0,dx,dy,sy,sx,zg=q['geo']; R=[]; C=[]; pl=0.; nt=nz=0; n=len(q['A']); az_=[np.radians(r['az']),np.radians(r['az_a'])]; pr=[torch.sign(xx*np.sin(a)-yy*np.cos(a)) for a in az_]
    for c in range(0,n,NB):
        A=q['A'][c:c+NB].astype(np.int32); B=q['B'][c:c+NB].astype(np.int32); m=len(A)
        if m<NB: A,B=[np.concatenate([z,np.zeros((NB-m,T,T),np.int32)]) for z in (A,B)]
        with torch.no_grad():
            a,b,V,z,_=sovm(torch.from_numpy(A),torch.from_numpy(B)); ok=(z>12)&(V.float().mean((1,2))>.35); ok[m:]=False; nz+=m-int(ok.sum()); nt+=int(ok.sum())
            if not ok.any(): continue
            a1,b1=torch.nan_to_num(a*V),torch.nan_to_num(b*V); L=cn(vhod2(a1,b1).to(torch.bfloat16).to(memory_format=torch.channels_last)).float()
            w=(-F.max_pool2d(-V.float()[:,None],25,1,12)>0)&ok[:,None,None,None]; w[...,:8,:]=False; w[...,-8:,:]=False; w[...,:8]=False; w[...,-8:]=False; pl+=float(w.sum())*dy*dy/1e6*(448/512)**2
            zz=torch.where(w,L,torch.full_like(L,-20.)); mx=F.max_pool2d(zz,17,1,8); pk=torch.nonzero((zz==mx)&(zz>POR))
            if not len(pk): continue
            t=zz[pk[:,0],pk[:,1],pk[:,2],pk[:,3]]; pn=pk.cpu().numpy(); tn=t.cpu().numpy(); o=np.argsort(-tn); g=pn[o,0]*2+pn[o,1]; cnt=np.bincount(g,minlength=2*NB); por=np.zeros(len(o),int); vid={}
            for j,v in enumerate(g): por[j]=vid.get(v,0); vid[v]=por[j]+1
            s=o[por<MAKS]; S_=torch.from_numpy(pn[s]).to(dev); i,k,y,x=S_.T; u=k==0; u3=u[:,None,None]; ca,cb=vyr(a1,i,y,x),vyr(b1,i,y,x); D=gau(b1,.7)-gau(a1,.7); d=vyr(D,i,y,x)*torch.where(u3,1.,-1.); sn,sq=torch.where(u3,cb,ca),torch.where(u3,ca,cb); lz=F.pad(zz,(H,H,H,H),value=-20.)[i[:,None,None],k[:,None,None],(y[:,None,None]+ar[None,:,None]+H),(x[:,None,None]+ar[None,None,:]+H)]; pz=lz>0
            kol=((rr>8)&(rr<28))[None]&~pz; kf=kol.float(); m1,m2=msr(sn,kf),msr(sq,kf); q1,q2=sn-m1[:,None,None],sq-m2[:,None,None]; s1,s2=msr(q1*q1,kf),msr(q2*q2,kf); ncc=msr(q1*q2,kf)/torch.sqrt(s1*s2+1e-9); h1,h2=sn-gau(sn,2.),sq-gau(sq,2.); rz=torch.sqrt((msr(h1*h1,kf)+1e-7)/(msr(h2*h2,kf)+1e-7)); bl=(rr<9)[None].float(); PR=torch.stack(pr)[k]; dip=(d*bl*PR).sum((1,2))/((d.abs()*bl).sum((1,2))+1e-6); dM=torch.where(bl>0,d,torch.full_like(d,-9.)).amax((1,2)); dm=torch.where(bl>0,d,torch.full_like(d,9.)).amin((1,2)); rad=torch.sqrt(pz.float().sum((1,2))/3.1416); op=F.max_pool2d(zz,11,1,5)[i,1-k,y,x]; Z4=F.avg_pool2d((zz>0).float(),4); ds=torch.sqrt((G4[0][None]-y[:,None,None])**2+(G4[1][None]-x[:,None,None])**2); far=((ds>25)&(ds<150)).float(); shar=msr(Z4[i,k],far); sh2=msr(Z4[i,1-k],far); st=torch.sqrt(s1)
            M=torch.stack([rad,dM,dm,dip,ncc,rz,shar,sh2,op,st,z[i]],1).cpu().numpy(); C.append(((torch.stack([ca,cb],1).clamp(-1,1.5)+1)/2.5*255).byte().cpu().numpy())
        n0=sum(len(z_) for z_ in C[:-1])
        for j,(v,p_) in enumerate(zip(s,pn[s])):
            ii,kk,y_,x_=[int(e) for e in p_]; Yt,Xt=q['yx'][ii+c]; X=x0+(Xt+x_+.5)*dx; Y=Y0-(Yt+y_+.5)*dy; e=M[j]; sos=int(((pn[:,0]==ii)&(pn[:,1]==kk)&(np.hypot(pn[:,2]-y_,pn[:,3]-x_)<150)).sum())-1
            R.append(dict(f=os.path.basename(f)[:-10],nap=1-2*kk,t=round(float(tn[v]),2),lon=round(float(np.degrees(X/RM)),6),lat=round(float(np.degrees(Y/RM)),6),r=round(float(e[0]),1),dmax=round(float(e[1]),2),dmin=round(float(e[2]),2),dip=round(float(e[3]),2),ncc=round(float(e[4]),2),rz=round(float(e[5]),2),shar=round(float(e[6]),4),shar2=round(float(e[7]),4),tob=round(float(e[8]),1),st=round(float(e[9]),3),zs=int(e[10]),sosed=sos,nt=int(cnt[ii*2+kk]),k=n0+j))
    if C: zap.submit(np.savez_compressed,f"{OUT}/{os.path.basename(f)[:-10]}.vyr.npz",C=np.concatenate(C))
    F_.write(''.join(json.dumps(o)+'\n' for o in R)+json.dumps(dict(gotov=os.path.basename(f),pl=round(pl,2),nt=nt,nz=nz,n=len(R),z=round(float(zg),1)))+'\n'); F_.flush(); return im,len(R),pl,nt
def gruz(Q):
    vid=set()
    while True:
        fs=[f for f in glob.glob(IN+'/*.gotov.npz') if f not in vid]
        if not fs:
            if os.path.exists(IN.rstrip('/')+'_KONEC'): break
            time.sleep(1); continue
        for f in sorted(fs,key=os.path.getmtime)[:40]:
            vid.add(f)
            try: q=dict(np.load(f)); Q.put((f,q,len(fs)))
            except Exception as e: print(f,repr(e)[:100],flush=True)
            if not SOHR: os.remove(f)
    Q.put(None)
if __name__=='__main__':
    SOHR=os.environ.get('SOHR')=='1'; F_=open(OUT+'/kand.jsonl','a'); Q=queue.Queue(3); threading.Thread(target=gruz,args=(Q,),daemon=True).start(); zap=ThreadPoolExecutor(2); t0=time.time(); n=NK=NT=0; S=0.
    while True:
        e=Q.get()
        if e is None: break
        f,q,och=e
        try: im,k,pl,nt=fajl(f,q,zap); n+=1; S+=pl; NK+=k; NT+=nt
        except Exception as ex: print(f,repr(ex)[:300],flush=True)
        if n%20==1: print(time.strftime('%H:%M:%S'),'fajlov',n,'plitok',NT,'km2',round(S),'kandidatov',NK,'ochered\'',och,'sek',round(time.time()-t0),flush=True)
    zap.shutdown(wait=True); print('KONEC',n,round(S),NK,flush=True)
