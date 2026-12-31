# N316 prohod316.py <pary.parquet> <papka plitok> <ves.pt> <vyhod> [porog=1.5] : plitki -> kandidaty (novoe i propavshee) s vyrezkami
import os,sys,time,json,glob,queue,threading,numpy as np,pandas as pd,torch,torch.nn.functional as F
sys.path.insert(0,'/content/mars'); from net316 import *; from para316 import krat
P=pd.read_parquet(sys.argv[1]); K={f"{r['id_a'][:-4]}__{r['id_b'][:-4]}":r for r in P.to_dict('records')}; IN=sys.argv[2]; OUT=sys.argv[4]; POR=float(sys.argv[5]) if len(sys.argv)>5 else 1.5; os.makedirs(OUT,exist_ok=True)
net=Set().to(dev); net.load_state_dict(torch.load(sys.argv[3])); net.eval(); torch.backends.cudnn.benchmark=True; F_=open(OUT+'/kand.jsonl','a'); H=32; RM=3396190.
yy,xx=torch.meshgrid(torch.arange(-H,H,device=dev).float(),torch.arange(-H,H,device=dev).float(),indexing='ij'); rr=torch.sqrt(yy**2+xx**2)
def vyrez(X,y,x):
    X=F.pad(X[None],(H,H,H,H))[0]; return X[y:y+2*H,x:x+2*H]
def paket(q,c,n=16):
    return torch.from_numpy(q['A'][c:c+n].astype(np.int32)),torch.from_numpy(q['B'][c:c+n].astype(np.int32))
def fajl(f):
    q=dict(np.load(f)); os.remove(f); im='__'.join(os.path.basename(f).split('__')[:2]); r=K[im]; x0,Y0,dx,dy,sy,sx,zg=q['geo']; R=[]; C=[]; pl=0.; nt=0; nz=0
    for c in range(0,len(q['A']),16):
        A,B=paket(q,c); a,b,V,z,_=sovm(A,B); v=V.float(); dol=v.mean((1,2)); ok=(z>12)&(dol>.35); nz+=int((~ok).sum())
        if not ok.any(): continue
        id_=torch.nonzero(ok)[:,0]; a,b,V,z=a[ok],b[ok],V[ok],z[ok]; w=-F.max_pool2d(-V.float()[:,None],25,1,12)[:,0]>0; w[:,:8]=False; w[:,-8:]=False; w[:,:,:8]=False; w[:,:,-8:]=False; pl+=float(w.sum())*dy*dy/1e6*(448/512)**2; nt+=len(a); a1,b1=a*V,b*V
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): L=(net(vhod(a1,b1)),net(vhod(b1,a1)))
        D=gau(b1,.7)-gau(a1,.7)
        for nap,zz in ((1,L[0]),(-1,L[1])):
            zz=torch.where(w,zz.float(),torch.full_like(zz.float(),-20.)); m=F.max_pool2d(zz[:,None],17,1,8)[:,0]; pk=torch.nonzero((zz==m)&(zz>POR)); dl=(zz>0).float().mean((1,2)).cpu().numpy(); np_=torch.bincount(pk[:,0],minlength=len(zz)).cpu().numpy()
            if not len(pk): continue
            t=zz[pk[:,0],pk[:,1],pk[:,2]]; o=torch.argsort(-t); cnt={}
            for u in o.tolist():
                i,y,x=pk[u].tolist()
                if cnt.get(i,0)>=6: continue
                cnt[i]=cnt.get(i,0)+1; S=b1 if nap>0 else a1; Q=a1 if nap>0 else b1; zc=vyrez(torch.sigmoid(zz[i]),y,x)>.5; s_=vyrez(S[i],y,x); q_=vyrez(Q[i],y,x); d_=vyrez(D[i],y,x)*nap; kol=(rr>8)&(rr<28)&~zc; n1=float((s_[kol]*q_[kol]).mean()-s_[kol].mean()*q_[kol].mean())/float(s_[kol].std()*q_[kol].std()+1e-6) if kol.sum()>100 else 0.; az=np.radians(r['az'] if nap>0 else r['az_a']); inc=r['inc'] if nap>0 else r['inc_a']; pr=(xx*np.sin(az)-yy*np.cos(az)); blz=(rr<9); dip=float((d_*blz*torch.sign(pr)).sum()/((d_.abs()*blz).sum()+1e-6)); far=torch.sqrt((torch.arange(T,device=dev)[:,None]-y).float()**2+(torch.arange(T,device=dev)[None]-x).float()**2); sos=(far>25)&(far<150); shar=float((zz[i][sos]>0).float().mean()); npz=int((((pk[:,0]==i)&(torch.sqrt((pk[:,1]-y).float()**2+(pk[:,2]-x).float()**2)<150))).sum())-1
                ti=int(id_[i])+c; Yt,Xt=q['yx'][ti]; X=x0+(Xt+x+.5)*dx; Y=Y0-(Yt+y+.5)*dy; R.append(dict(im=im,nap=nap,t=round(float(t[u]),2),lon=round(float(np.degrees(X/RM)),6),lat=round(float(np.degrees(Y/RM)),6),r=round(float(np.sqrt(zc.sum().item()/3.14)),1),dmax=round(float(d_[rr<9].max()),2),dmin=round(float(d_[rr<9].min()),2),dip=round(dip,2),ncc=round(n1,2),shar=round(shar,4),sosed=npz,dl=round(float(dl[i]),4),nt=int(np_[i]),zs=round(float(z[i]),0),pl=[int(Yt)+y,int(Xt)+x],k=len(C))); C.append(torch.stack([a1[i],b1[i]]).cpu() if False else torch.stack([vyrez(a1[i],y,x),vyrez(b1[i],y,x)]).clamp(-1,1.5).half().cpu())
    if C: np.savez_compressed(f"{OUT}/{os.path.basename(f)[:-10]}.vyr.npz",C=((torch.stack(C).float()+1)/2.5*255).byte().numpy())
    for o in R: F_.write(json.dumps(o)+'\n')
    F_.write(json.dumps(dict(gotov=os.path.basename(f),pl=round(pl,2),nt=nt,nz=nz,n=len(R),z=round(float(zg),1)))+'\n'); F_.flush(); return im,len(R),pl,nt
if __name__=='__main__':
    t0=time.time(); n=0; S=0.; NK=0; pust=0
    while True:
        fs=sorted(glob.glob(IN+'/*.gotov.npz'),key=os.path.getmtime)
        if not fs:
            if os.path.exists(IN.rstrip('/')+'_KONEC'): break
            time.sleep(1); continue
        for f in fs[:8]:
            try: im,k,pl,nt=fajl(f); n+=1; S+=pl; NK+=k
            except Exception as e: print(f,repr(e)[:200],flush=True); (os.path.exists(f) and os.remove(f))
            if n%20==0: print(time.strftime('%H:%M:%S'),'fajlov',n,'km2',round(S),'kandidatov',NK,'ochered\'',len(fs),'sek',round(time.time()-t0),flush=True)
    print('KONEC',n,round(S),NK,flush=True)
