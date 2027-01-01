# N320 prohodL3.py (set' net320: sem' vhodov, fon 40) <pary.parquet> <papka plitok> <ves2.pt> <vyhod> [porog=1.5] : plitki -> poyavivsheesya (nap=1) i propavshee (nap=-1), bystryj prohod
import os,sys,time,json,glob,queue,threading; from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from net316b import *; import net316,set313,stupen2; from net320 import Set3,vhod3; torch.backends.cudnn.benchmark=True; TIP=torch.bfloat16 if dev=='cuda' else torch.float32
P=pd.read_parquet(sys.argv[1]); K={f"{r['id_a'][:-4]}__{r['id_b'][:-4]}":r for r in P.to_dict('records')}; IN=sys.argv[2]; OUT=sys.argv[4]; POR=float(sys.argv[5]) if len(sys.argv)>5 else 1.5; os.makedirs(OUT,exist_ok=True); NB=16; H=32; RM=float(os.environ.get('RM','1737400')); MAKS=6
net=Set3().to(dev); net.load_state_dict({k:(v.float() if v.is_floating_point() else v) for k,v in torch.load(sys.argv[3],map_location=dev).items()}); net=net.eval().to(TIP).to(memory_format=torch.channels_last); cn=torch.compile(net) if dev=='cuda' else net
ar=torch.arange(-H,H,device=dev); yy,xx=torch.meshgrid(ar.float(),ar.float(),indexing='ij'); rr=torch.sqrt(yy**2+xx**2); G4=torch.stack(torch.meshgrid(torch.arange(T//4,device=dev)*4+1.5,torch.arange(T//4,device=dev)*4+1.5,indexing='ij'))
import set313 as s3
def gf(x,s):
    """to zhe, chto gau, no cherez umen'shennuyu kartinku"""
    p=4 if s>=16 else 2; y=F.avg_pool2d(x[:,None],p)[:,0]; return F.interpolate(gau(y,math.sqrt(s*s-(p*p-1)/12.-p*p/6.)/p)[:,None],scale_factor=p,mode='bilinear',align_corners=False)[:,0]
def normb(I):
    V=I>0; V=-F.max_pool2d(-V.float()[:,None],5,1,2)[:,0]>0; v=V.float(); g=gf(I*v,40.)/gf(v,40.).clamp(min=1e-3); return ((I/g.clamp(min=1.)-1)*v).clamp(-.95,3.),V
def polb(X): return gau(X,1.2)-gf(X,6.)
def sovm_b(A,B,md=60,blk=160,sh=88):
    a,VA=normb(A); b,VB=normb(B); n,Hh,W=a.shape; nr=lambda S,V:(S*V/torch.sqrt(((S*V)**2).sum((-2,-1),keepdim=True)/V.sum((-2,-1),keepdim=True).clamp(min=1)+1e-9)).clamp(-4,4); va,vb=VA.float(),VB.float(); a0=a*va; b0=b*vb; SA=nr(polb(a0),va); SB=nr(polb(b0),vb)
    Ah,Bh=[F.avg_pool2d(z[:,None],2)[:,0] for z in (SA,SB)]; d,z=s3._ncc(torch.fft.rfft2(Ah,s=(320,320)),torch.fft.rfft2(Bh,s=(320,320)),320,md//2); d=d*2; Pp=d[:,None,None,:].expand(n,Hh,W,2).clone(); y0=torch.arange((Hh-blk)%sh//2,Hh-blk+1,sh,device=dev); ny=len(y0); hw=torch.hann_window(blk,device=dev); hann=hw[:,None]*hw[None]; un=lambda X:X.unfold(1,blk,sh).unfold(2,blk,sh); aU=un(SA*va)*hann; Fa=torch.fft.rfft2(aU,s=(192,192)); cc=(y0+blk/2.); yv=((torch.arange(Hh,device=dev)+.0)-cc[0])/(cc[-1]-cc[0])*2-1; gy,gx=torch.meshgrid(yv,yv,indexing='ij'); Gs=torch.stack([gx,gy],-1)[None].expand(n,-1,-1,-1)
    for mm in (12,4):
        Bw=varp(SB,Pp,'bilinear'); Vw=varp(vb,Pp,'bilinear')>.99; v=(VA&Vw).float(); ok=un(v).mean((-2,-1)); e,q=s3._ncc(Fa,torch.fft.rfft2(un(Bw*v)*hann,s=(192,192)),192,mm); g=(q>6)&(ok>.4); e=torch.where(g[...,None],e,torch.full_like(e,float('nan'))); f=e.reshape(n,-1,2); m_=torch.nan_to_num(torch.nanmedian(f,1).values); bad=~g|((e-m_[:,None,None]).abs().max(-1).values>5); e=torch.where(bad[...,None],m_[:,None,None].expand_as(e),torch.nan_to_num(e)); Pp=Pp+F.grid_sample(e.permute(0,3,1,2),Gs,mode='bicubic' if ny>3 else 'bilinear',padding_mode='border',align_corners=True).permute(0,2,3,1)
    Bw=varp(b0,Pp); V=VA&(varp(vb,Pp,'bilinear')>.99); vv=V.float(); bp=lambda X:torch.sqrt((((gau(X,1.)-gf(X,6.))*vv)**2).sum((1,2))/vv.sum((1,2)).clamp(min=1)+1e-9); k=(bp(a)/bp(Bw)).clamp(.5,2.); return a,Bw*k[:,None,None],V,z,Pp
ZP=float(os.environ.get('ZP','12'))
def tg(A): return torch.from_numpy(A if A.dtype==np.uint8 else A.astype(np.int32)).to(dev,non_blocking=True).float()
def vyr(X,i,y,x): X=F.pad(X,(H,H,H,H)); return X[i[:,None,None],(y[:,None,None]+ar[None,:,None]+H),(x[:,None,None]+ar[None,None,:]+H)]
def msr(X,m): return (X*m).sum((1,2))/m.sum((1,2)).clamp(min=1)
def fajl(f,q,zap):
    im='__'.join(os.path.basename(f).split('__')[:2]); r=K[im]; x0,Y0,dx,dy,sy,sx,zg=q['geo']; R=[]; C=[]; pl=0.; nt=nz=0; n=len(q['A']); az_=[np.radians(r['az']),np.radians(r['az_a'])]; pr=[torch.sign(xx*np.sin(a)-yy*np.cos(a)) for a in az_]
    for c in range(0,n,NB):
        A=q['A'][c:c+NB]; B=q['B'][c:c+NB]; m=len(A)
        if m<NB: A,B=[np.concatenate([z,np.zeros((NB-m,T,T),z.dtype)]) for z in (A,B)]
        with torch.no_grad():
            a,b,V,z,_=sovm_b(tg(A),tg(B)); ok=(z>ZP)&(V.float().mean((1,2))>.35); ok[m:]=False; nz+=m-int(ok.sum()); nt+=int(ok.sum())
            if not ok.any(): continue
            a1,b1=torch.nan_to_num(a*V),torch.nan_to_num(b*V); L=cn(vhod3(a1,b1).to(TIP).to(memory_format=torch.channels_last)).float()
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
    vid=set(); INS=IN.split(',')
    while True:
        fs=[]
        if os.path.exists('/content/luna/STOP'): break
        for I_ in INS:
            fs=[f for f in glob.glob(I_+'/*.gotov.npz') if f not in vid]
            if fs: break
        if not fs:
            if all(os.path.exists(I_.rstrip('/')+'_KONEC') for I_ in INS): break
            time.sleep(1); continue
        for f in sorted(fs,key=os.path.getmtime)[:6]:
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
