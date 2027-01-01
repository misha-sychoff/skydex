# N343 sid343.py : "sid mesta": kazhdyj krupnyj piksel' opisan 5 cvetami i K otklikami na sostoyanie vozduha i teleskopa;
# kazhdyj kadr opisan K chislami. kadr = cveta + sostoyanie kadra * otkliki. ostatok "vse krome nego" schitaetsya tochno (rychagi)
import sys,json,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/content/ps'); import fiz343 as FZ
dev=FZ.dev
def korob(T,r=2): return F.avg_pool2d(T[None,None],2*r+1,1,r)[0,0]
class Sid:
    def __init__(s,nm,K=12,dt=.02,vlozh=None,kad=None,tiho=True,np_=120000,iter_=12,seed=0):
        t0=time.time(); ku=FZ.Kub(nm,vlozh,kad); ku.stopki(); ku.kalib(); ku.stopki(); s.ku=ku; N,H,W=ku.N,ku.H,ku.W; s.N,s.H,s.W=N,H,W; s.b=ku.b; K=min(K,max(2,N//8)); s.K=K; onb=F.one_hot(ku.b,5).float()
        T=torch.where(ku.S0>0,ku.S1/ku.S0.clamp(min=1e-12),0.); est=torch.tensor([n>0 for n in ku.nb],device=dev); sb=torch.stack([1/torch.sqrt(ku.S0[c][ku.S0[c]>0].median()) if est[c] else torch.tensor(1e9,device=dev) for c in range(5)])
        nb=torch.tensor(ku.nb,device=dev).float(); wb=torch.where(est,1/(sb**2),0.); Tr=(T*wb[:,None,None]).sum(0)/wb.sum(); num=torch.stack([korob(T[c].clamp(min=0)) for c in range(5)]); den=korob(Tr.clamp(min=0)); srn=1/torch.sqrt(wb.sum()); cb=(num/den.clamp(min=srn*.5)).clamp(.02,8); cb=torch.where(den>srn*.8,cb,1.); s.T,s.Tr,s.cb=T,Tr,cb
        gk=torch.tensor([k['k']/max(k['gain'],.3) for k in ku.kad],device=dev).float()*ku.c; s.gk=gk; s.sg=torch.stack([F.interpolate(ku.E[i:i+1,None],size=((ku.E.shape[1]-1)*16+1,(ku.E.shape[2]-1)*16+1),mode='bilinear',align_corners=True)[0,0].half() for i in range(N)]); s.sg=F.pad(s.sg.float()[None],(0,max(0,W-s.sg.shape[2]),0,max(0,H-s.sg.shape[1])),mode='replicate')[0,:,:H,:W].half()
        # yarkie pikseli dlya razlozheniya
        sm=torch.stack([ (s.sg[i].float()*ku.c[i])[::4,::4].median() for i in range(N)]); torch.manual_seed(seed); sn=(T/torch.stack([sm[ku.b==c].median() if est[c] else torch.tensor(1e9,device=dev) for c in range(5)])[:,None,None]); j=torch.nonzero(((sn>12).sum(0)>=min(3,int(est.sum())))&(Tr<8000)); j=j[torch.randperm(len(j),device=dev)[:np_]]; s.nj=len(j)
        Y,V,OK=s.kuski(j[:,0],j[:,1]); tb=T[:,j[:,0],j[:,1]]; tr=Tr[j[:,0],j[:,1]].clamp(min=1e-3); c_=cb[:,j[:,0],j[:,1]]; m=(c_[ku.b]*tr); D=(Y-tb[ku.b])/m; Wt=OK.float()/(V/m**2+.01**2); Wt=torch.where(D.abs()<.7,Wt,0.)
        D0=torch.where(Wt>0,D,0.); D0=D0-(onb@((onb.T@(D0*(Wt>0)))/(onb.T@(Wt>0).float()).clamp(min=1))); wn=torch.sqrt(Wt.mean(0)); U,_,_=torch.linalg.svd((D0*wn).double()@(D0*wn).double().T); A=U[:,:K].float()
        def norm(A): A=A-onb@((onb.T@A)/onb.sum(0)[:,None].clamp(min=1)); q,r=torch.linalg.qr(A); return q*np.sqrt(N)
        A=norm(A); I5=torch.eye(5,device=dev)
        for it in range(iter_):
            P=torch.cat([onb,A],1); G=torch.einsum('jp,ja,jb->pab',Wt,P,P)+torch.diag(torch.cat([torch.full((5,),1.,device=dev),torch.full((K,),25.,device=dev)])); g=torch.einsum('jp,ja->pa',Wt*D,P); B=torch.linalg.solve(G,g); R=B[:,5:]; E=D-onb@B[:,:5].T; 
            if it>1: Z=(E-A@R.T)*torch.sqrt(Wt.clamp(min=0)); Wt=torch.where(Z.abs()<6,Wt,0.) if it%3==0 else Wt
            M=torch.einsum('jp,pa,pb->jab',Wt,R,R)+1e-3*torch.eye(K,device=dev)*Wt.sum(1).mean()*R.pow(2).mean(); v=torch.einsum('jp,pa->ja',Wt*E,R); A=norm(torch.linalg.solve(M,v))
        P=torch.cat([onb,A],1); G=torch.einsum('jp,ja,jb->pab',Wt,P,P)+torch.diag(torch.cat([torch.full((5,),1.,device=dev),torch.full((K,),25.,device=dev)])); B=torch.linalg.solve(G,torch.einsum('jp,ja->pa',Wt*D,P)); s.A=A; s.tau=B[:,5:].pow(2).mean(0).sqrt(); s.t1=time.time()-t0
        s.polnoe(dt); ku.q=ku.bad=ku.C=None; s.sg=None; torch.cuda.empty_cache() if dev=='cuda' else None; s.t=time.time()-t0
        if not tiho: print('sid',nm.split('/')[-1],'kadrov',N,'K',K,'yarkih',s.nj,'otkliki',s.tau.cpu().numpy().round(3)[:6],round(s.t1,1),round(s.t,1),'s',flush=True)
    def kuski(s,y,x):
        ku=s.ku; sg=s.sg[:,y,x].float()*ku.c[:,None]; Y=torch.where(ku.bad[:,y,x],0.,torch.sinh(ku.q[:,y,x].float()/20.)*2.*sg)
        Tm=s.T[s.b][:,y,x] if False else s.T[:,y,x][s.b].clamp(min=0); return Y,sg**2+Tm*s.gk[:,None],~ku.bad[:,y,x]
    def ryad(s,a,b):
        ku=s.ku; sg=s.sg[:,a:b].float()*ku.c[:,None,None]; Y=torch.where(ku.bad[:,a:b],0.,torch.sinh(ku.q[:,a:b].float()/20.)*2.*s.sg[:,a:b].float())
        if ku.dob:
            for i,L in ku.dob.items():
                for y0,x0,p in L:
                    u,v=max(a,y0),min(b,y0+p.shape[0])
                    if u<v: Y[i,u-a:v-a,x0:x0+p.shape[1]]+=p[u-y0:v-y0]
        return Y*ku.c[:,None,None],sg,~ku.bad[:,a:b]
    def polnoe(s,dt,ch=96):
        ku=s.ku; N,H,W,K=s.N,s.H,s.W,s.K; h=torch.float16; s.u=torch.zeros(N,H,W,dtype=h,device=dev); s.S=torch.zeros(N,H,W,dtype=h,device=dev); s.ok=torch.zeros(N,H,W,dtype=torch.bool,device=dev); s.g=torch.stack([(s.sg[i].float()*ku.c[i])[::4,::4].median() for i in range(N)]); onb=F.one_hot(s.b,5).float(); A=s.A; t=ku.t.cpu().numpy(); o=np.argsort(t); sz=np.zeros(N,int); k=0
        for a,b in zip(o[:-1],o[1:]):
            if t[b]-t[a]>90: k+=1
            sz[b]=k
        iu=torch.triu_indices(K,K,device=dev); AA=(A[:,iu[0]]*A[:,iu[1]]); gr=[np.flatnonzero(sz==q).tolist() for q in range(k+1)] if dt>1 else None; s.M5=torch.zeros(5,H,W,device=dev)
        for a in range(0,H,ch):
            b=min(H,a+ch); Y,sg,ok=s.ryad(a,b); p=(b-a)*W; Y=Y.reshape(N,p); sg=sg.reshape(N,p); ok=ok.reshape(N,p); cb=s.cb[:,a:b].reshape(5,p); T=s.T[:,a:b].reshape(5,p); Tr=s.Tr[a:b].reshape(p); tm=F.max_pool2d(s.Tr[None,None,max(0,a-2):b+2],5,1,2)[0,0][(a-max(0,a-2)):(a-max(0,a-2))+(b-a)].reshape(p).clamp(min=0)
            v=sg**2+T[s.b].clamp(min=0)*s.gk[:,None]+(.008*T[s.b])**2; md=s.ku.med[:,a:b].reshape(5,p)[s.b]; net=(Y-md).abs()<7*torch.sqrt(v+(.25*T[s.b].clamp(min=0))**2); w=torch.where(ok&net,1/v,0.); pr=1/((s.tau[:,None]*(tm*.6+.2*Tr.clamp(min=0))[None])**2+(1e-3*s.g.median())**2)   # K x p
            def reshit(w,zhdat=None):
                """normal'nye uravneniya po pikselyam; vozvrashchaet beta (p,5+K) i obratnuyu matricu"""
                G=torch.zeros(p,5+K,5+K,device=dev); r=torch.zeros(p,5+K,device=dev)
                for c in range(5):
                    J=torch.nonzero(s.b==c)[:,0]
                    if zhdat is not None: J=J[~torch.isin(J,zhdat)]
                    if not len(J): G[:,c,c]=1.; continue
                    wj=w[J]; yj=Y[J]*wj; q=cb[c]; G[:,c,c]=wj.sum(0)+1e-6/(s.g[J].median()**2); Sa=(A[J].T@wj)*q; G[:,c,5:]=Sa.T; G[:,5:,c]=Sa.T; S2=(AA[J].T@wj)*q*q; G[:,5+iu[0],5+iu[1]]+=S2.T; r[:,c]=yj.sum(0); r[:,5:]+=((A[J].T@yj)*q).T
                lo=torch.tril_indices(K,K,-1,device=dev); G[:,5+lo[0],5+lo[1]]=G[:,5+lo[1],5+lo[0]]; d=torch.arange(K,device=dev); G[:,5+d,5+d]+=pr.T; L=torch.linalg.cholesky_ex(G)[0]; Gi=torch.cholesky_inverse(L); return torch.einsum('pab,pb->pa',Gi,r),Gi
            def pred(be,Gi,J):
                f=cb[s.b[J]]; M=be[:,:5].T[s.b[J]]+f*(A[J]@be[:,5:].T); # phi' Gi phi
                q=torch.diagonal(Gi,dim1=1,dim2=2)[:,:5].T[s.b[J]].clone(); GA=torch.einsum('pab,jb->jpa',Gi[:,:5,5:],A[J]); q+=2*f*GA.gather(2,s.b[J][:,None,None].expand(-1,p,1))[:,:,0]; q+=f*f*torch.einsum('ja,pab,jb->jp',A[J],Gi[:,5:,5:],A[J]); return M,q.clamp(min=0)
            al=torch.arange(N,device=dev)
            for it in range(3):
                be,Gi=reshit(w); M,q=pred(be,Gi,al); hh=(w*q).clamp(max=.98); e=(Y-M)/(1-hh); vp=torch.where(w>0,v/(1-hh),v+q); z=e/torch.sqrt(vp)
                if it<2: w=torch.where(ok&net&(z.abs()<(8 if it==0 else 5)),1/v,0.)
            s.M5[:,a:b]=be[:,:5].T.reshape(5,b-a,W)
            if gr is not None:
                for J in gr:
                    J=torch.tensor(J,device=dev); be,Gi=reshit(w,J); M,q=pred(be,Gi,J); e[J]=Y[J]-M; vp[J]=v[J]+q; z[J]=e[J]/torch.sqrt(vp[J])
            good=ok&torch.isfinite(z)&(vp<400*v); s.u[:,a:b]=torch.where(good,z,0.).clamp(-3e4,3e4).reshape(N,b-a,W).half(); s.S[:,a:b]=(torch.sqrt(vp)/s.g[:,None]).clamp(max=6e4).reshape(N,b-a,W).half(); s.ok[:,a:b]=good.reshape(N,b-a,W)
        sr=torch.stack([1/torch.sqrt(ku.S0[c].median().clamp(min=1e-12)) for c in range(5)]); s.st=torch.asinh(s.T/sr[:,None,None]).div(3).half(); s.tt=ku.t; s.my=ku.myag
    # soglasie s Gotov: u - ostatok v edinicah s, vf=1
    @property
    def s_(s): return s.S
class Kak:
    """obertka: tot zhe vid, chto u set343.Gotov, chtoby iskat' tem zhe kodom"""
    def __init__(s,sd): s.ku=sd.ku; s.N,s.H,s.W=sd.N,sd.H,sd.W; s.u=sd.u; s.s=sd.S; s.ok=sd.ok; s.g=sd.g; s.st=sd.st; s.sd=sd; s.T=_T(sd); s.vf=_Ed(sd)
class _T:
    def __init__(s,sd): s.sd=sd
    def __getitem__(s,i): return s.sd.T[s.sd.b[i]]/s.sd.g[i]
class _Ed:
    def __init__(s,sd): s.sd=sd
    def __getitem__(s,i): return torch.ones(s.sd.H,s.sd.W,device=dev)
