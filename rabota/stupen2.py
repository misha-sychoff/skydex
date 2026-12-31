# N313 stupen' 2: stopka odnoj kletki -> sovmeshchenie, podgonka (postoyannaya + povorot Solnca + stupen'ka), kandidaty
import os,sys,json,struct,time,numpy as np,pandas as pd,torch,torch.nn.functional as F,zstandard
NP=512
def zagol(f):
    with open(f,'rb') as g:
        n=struct.unpack('<I',g.read(4))[0]; H=json.loads(g.read(n)); p=4+n
    for h in H: h['o']=p; p+=h['l']; h['n']=os.path.basename(f)[:-3]
    return H
def ukaz(d,est=None):
    R=[]; 
    for x in os.listdir(d):
        if x.endswith('.kl') and (est is None or x not in est):
            R+=zagol(os.path.join(d,x)); 
            if est is not None: est.add(x)
    return pd.DataFrame(R)
def kadry(d,g,dev):
    """g: stroki ukazatelya odnoj kletki -> I (N,512,512), V"""
    z=zstandard.ZstdDecompressor(); O=[]
    for r in g.itertuples():
        with open(os.path.join(d,r.n+'.kl'),'rb') as f: f.seek(r.o); O.append(np.frombuffer(z.decompress(f.read(r.l),max_output_size=NP*NP),np.uint8).reshape(NP,NP))
    q=torch.from_numpy(np.stack(O)).to(dev).float(); p=torch.tensor(g.p9.values,dtype=torch.float32,device=dev)[:,None,None]; V=q>0; return ((q/250)**2*(p+4)-4)*V,V
def gau(x,s):
    """gauss po poslednim dvum osyam, x (N,H,W)"""
    r=int(3*s+1); k=torch.exp(-.5*(torch.arange(-r,r+1,device=x.device)/s)**2); k=(k/k.sum()).to(x.dtype); x=x[:,None]; x=F.conv2d(F.pad(x,(r,r,0,0)),k[None,None,None]); return F.conv2d(F.pad(x,(0,0,r,r)),k[None,None,:,None])[:,0]
def vys(I,V,s=20.):
    """dolya ot sglazhennogo fona, i shum"""
    v=V.float(); g=gau(I*v,s)/gau(v,s).clamp(min=1e-3); g=g.clamp(min=2.); R=(I/g-1)*v; sh=.62*torch.sqrt((g/30+3.7).clamp(min=3.7))/g; return R,sh,g
def sdvigi(R,V,md=50,por=8.):
    """vse poparnye sdvigi (piksel') i resheniya: -> s (N,2), ok, tablica par"""
    N=len(R); S=gau(R,1.2)-gau(R,6.); sd=torch.sqrt((S**2*V).sum((1,2))/V.sum((1,2)).clamp(min=1)); S=(S/sd[:,None,None]).clamp(-4,4)*V; Fq=torch.fft.rfft2(S,s=(1024,1024)); i,j=torch.triu_indices(N,N,1,device=R.device); P=[]
    iy=torch.cat([torch.arange(0,md+1),torch.arange(1024-md,1024)]).to(R.device); 
    for a in range(0,len(i),48):
        X=torch.fft.irfft2(Fq[i[a:a+48]]*Fq[j[a:a+48]].conj(),s=(1024,1024)); X=X[:,iy][:,:,iy]; X=torch.roll(X,(md,md),(1,2)); W=2*md+1; m=X.flatten(1); k=m.argmax(1); y,x=k//W,k%W; pk=m.gather(1,k[:,None])[:,0]; me=m.median(1).values; mad=1.48*(m-me[:,None]).abs().median(1).values; b=torch.arange(len(k),device=R.device); yc=y.clamp(1,W-2); xc=x.clamp(1,W-2); c=X[b,yc,xc]; l,u=X[b,yc-1,xc],X[b,yc+1,xc]; dy=.5*(l-u)/(l-2*c+u-1e-6); l,u=X[b,yc,xc-1],X[b,yc,xc+1]; dx=.5*(l-u)/(l-2*c+u-1e-6); P.append(torch.stack([yc-md+dy.clamp(-1,1),xc-md+dx.clamp(-1,1),(pk-me)/(mad+1e-6)],1))
    P=torch.cat(P).cpu().numpy(); i=i.cpu().numpy(); j=j.cpu().numpy(); g=P[:,2]>por; s=np.zeros((N,2)); ok=np.zeros(N,bool)
    # svyaznaya gruppa i vzveshennoe reshenie: s_j - s_i = d (sdvig j otnositel'no i s obratnym znakom)
    if g.sum()<3: return s,ok,(i,j,P)
    w=np.minimum(P[:,2],30.)
    for it in range(8):
        A=np.zeros((N,N)); B=np.zeros((N,2)); np.add.at(A,(i[g],i[g]),w[g]); np.add.at(A,(j[g],j[g]),w[g]); np.add.at(A,(i[g],j[g]),-w[g]); np.add.at(A,(j[g],i[g]),-w[g]); np.add.at(B,i[g],w[g][:,None]*P[g,:2]); np.add.at(B,j[g],-w[g][:,None]*P[g,:2]); s=np.linalg.lstsq(A+1e-6*np.eye(N),B,rcond=None)[0]; e=np.hypot(*(s[i]-s[j]-P[:,:2]).T); g2=(P[:,2]>por)&(e<max(1.0,3*np.median(e[g]))); 
        if (g2==g).all(): break
        g=g2
        if g.sum()<3: return s,ok,(i,j,P)
    n=np.bincount(i[g],minlength=N)+np.bincount(j[g],minlength=N)
    # samaya bol'shaya svyaznaya chast'
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components; c=connected_components(sp.csr_matrix((np.ones(g.sum()),(i[g],j[g])),shape=(N,N)),directed=False)[1]; t=np.bincount(c[n>0]).argmax() if (n>0).any() else 0; ok=(c==t)&(n>=2); s=s-np.median(s[ok],0) if ok.any() else s; return s,ok,(i,j,P)
def sdvin(X,s,mode='bicubic'):
    """X (N,H,W) sdvinut' tak, chtoby sovpalo: novoe(y,x)=X(y+sy,x+sx)"""
    N,H,W=X.shape; yy,xx=torch.meshgrid(torch.arange(H,device=X.device).float(),torch.arange(W,device=X.device).float(),indexing='ij'); s=torch.as_tensor(s,device=X.device).float(); gy=(yy[None]+s[:,0,None,None]+.5)/H*2-1; gx=(xx[None]+s[:,1,None,None]+.5)/W*2-1; return F.grid_sample(X[:,None],torch.stack([gx,gy],-1),mode=mode,padding_mode='zeros',align_corners=False)[:,0]

def kov(R,V,usad=.02):
    """N x N vtoroj moment po obshchim tochkam"""
    N=len(R); r=(R*V).clamp(-1.5,1.5).reshape(N,-1); v=V.float().reshape(N,-1); n=(v@v.T).clamp(min=1.); C=(r@r.T)/n; ma=(n<4000); d=torch.diagonal(C).clamp(min=1e-5); q=torch.sqrt(d[:,None]*d[None]); C=torch.where(ma,.0*q,C); C=C*(1-usad); C[range(N),range(N)]=d*(1+usad); return C
def obr(C):
    e,U=torch.linalg.eigh(C.double()); e=e.clamp(min=float(e.max())*1e-5); return (U@torch.diag(1/e)@U.T).float()
def pole(D,H,W):
    """(N,2,n,n) uzly -> (N,H,W,2)"""
    return F.interpolate(D,size=(H,W),mode='bicubic',align_corners=False).permute(0,2,3,1)
def varp(X,P,mode='bicubic'):
    N,H,W=X.shape; yy,xx=torch.meshgrid(torch.arange(H,device=X.device).float(),torch.arange(W,device=X.device).float(),indexing='ij'); gy=(yy[None]+P[...,0]+.5)/H*2-1; gx=(xx[None]+P[...,1]+.5)/W*2-1; return F.grid_sample(X[:,None],torch.stack([gx,gy],-1),mode=mode,padding_mode='zeros',align_corners=False)[:,0]
def utochnit(R,V,s,nb=4,it=4,verb=False):
    """lokal'noe sovmeshchenie kazhdogo kadra so svoim predskazaniem; R,V ishodnye -> R0,V0,pole uzlov"""
    N,H,W=R.shape; D=torch.zeros(N,2,nb,nb,device=R.device); D[:,0]=torch.as_tensor(s[:,0],device=R.device).float()[:,None,None]; D[:,1]=torch.as_tensor(s[:,1],device=R.device).float()[:,None,None]; Vf=V.float(); L=[]
    for k in range(it):
        P=pole(D,H,W); R0=varp(R,P); V0=varp(Vf,P,'bilinear')>.99; sg=2. if k<2 else 1.; v=V0.float(); S=gau(R0*v,sg)/gau(v,sg).clamp(min=.05)*v; C=kov(S,V0,.05); Ci=obr(C); E=(Ci@S.reshape(N,-1)).reshape(N,H,W)/torch.diagonal(Ci)[:,None,None]; Ph=(S-E); gy=torch.zeros_like(Ph); gx=torch.zeros_like(Ph); gy[:,1:-1]=(Ph[:,2:]-Ph[:,:-2])/2; gx[:,:,1:-1]=(Ph[:,:,2:]-Ph[:,:,:-2])/2
        m=v*(Ph.abs()<1); e=E.clamp(-.5,.5)*m; gy=gy*m; gx=gx*m; b=H//nb; f=lambda z:F.avg_pool2d(F.pad(z[:,None],(b//4,)*4),b+b//2,stride=b)[:,0]; a11,a12,a22,b1,b2=f(gy*gy),f(gy*gx),f(gx*gx),f(gy*e),f(gx*e); lam=.02*(a11+a22).mean()+1e-9; a11=a11+lam; a22=a22+lam; dt=a11*a22-a12*a12; dy=(a22*b1-a12*b2)/dt; dx=(a11*b2-a12*b1)/dt; d=torch.stack([dy,dx],1).clamp(-2,2); D=D-d; D=D-D.mean(0,keepdim=True)+D.new_tensor(0.); L.append(float(d.abs().median()))
        if verb: print('  popravka',round(L[-1],3),'ostatok',round(float(e.std()),4),flush=True)
    P=pole(D,H,W); return varp(R,P),varp(Vf,P,'bilinear')>.99,D,L

def stup(dn,lo,mn=3,raz=8.,dl=6.,par=3):
    """razbieniya po vremeni mezhdu proletami dal'she raz sutok: s kazhdoj storony >=mn kadrov i ne men'she par kadrov s kazhdoj storony imeyut soseda po dolgote Solnca (dl) na drugoj"""
    o=np.sort(dn); T=[(o[k]+o[k+1])/2 for k in range(len(o)-1) if o[k+1]-o[k]>raz and k+1>=mn and len(o)-k-1>=mn]; D=np.abs((lo[:,None]-lo[None]+180)%360-180)<=dl; Q=[]
    for t in T:
        a=dn<t; b=~a; n1=D[a][:,b].any(1).sum(); n2=D[b][:,a].any(1).sum()
        if min(n1,n2)>=par: Q.append(t)
    return np.array(Q)
def meshayut(lo,la,m=2):
    l=np.radians(lo); return np.stack([np.ones_like(l)]+[f(k*l) for k in range(1,m+1) for f in (np.cos,np.sin)],0).astype(np.float32)
def poisk(R0,V0,lo,dn,M,Hs,sc=(1,2,4,8),nbl=4,m=2,dl=6.):
    """Hs (K,N) stupen'ki 0/1; M maska kletki; meshayushchie: nizkie garmoniki dolgoty Solnca -> karty z, t, nomer stupen'ki, velichina, chislo kadrov"""
    N,H,W=R0.shape; v0=V0.float(); O={}; dv=R0.device; A0=torch.tensor(meshayut(lo,None,m),device=dv); Dl=torch.tensor((np.abs((lo[:,None]-lo[None]+180)%360-180)<=dl).astype(np.float32),device=dv)
    for s in sc:
        nv=gau(v0,s); S=gau(R0*v0,s)/nv.clamp(min=.05); Vs=(nv>.7)&M; S=S*Vs
        C=kov(S,Vs,.01); b=H//nbl; Z_=[torch.zeros(H,W,device=dv) for _ in range(4)]; Kb=torch.zeros(H,W,dtype=torch.long,device=dv)
        for i in range(nbl):
            for j in range(nbl):
                w=(slice(i*b,(i+1)*b),slice(j*b,(j+1)*b)); mb=M[w]
                if mb.sum()<200: continue
                d=(Vs[(slice(None),)+w]&mb[None]).sum((1,2)).float()/mb.sum(); k=torch.nonzero(d>.97)[:,0]; n=len(k)
                if n<9: continue
                X=S[(k,)+w].reshape(n,-1); Ci=obr(C[k][:,k]); A=A0[:,k]; e,U=torch.linalg.eigh((A@Ci@A.T).double()); g=e>e.max()*1e-6; Q=(U[:,g]@torch.diag(1/e[g])@U[:,g].T).float(); P=Ci-Ci@A.T@Q@A@Ci; na=int(g.sum()); Y=P@X; q=(X*Y).sum(0).clamp(min=1e-9); h=Hs[:,k]; D=Dl[k][:,k]; n1=(((h@D)>0)*(1-h)).sum(1); n2=((((1-h)@D)>0)*h).sum(1); g=(n1>=3)&(n2>=3)
                if not g.any() or n-na<4: continue
                kk=torch.nonzero(g)[:,0]; h=h[g]; hh=torch.einsum('ka,ab,kb->k',h,P,h).clamp(min=1e-9); z=(h@Y)/torch.sqrt(hh)[:,None]; t=z/torch.sqrt((q[None]-z**2).clamp(min=1e-9)/(n-na-1)); u=torch.minimum(z.abs(),t.abs()); a=u.max(0); zz=z.gather(0,a.indices[None])[0]; tt=t.gather(0,a.indices[None])[0]; gg=((h@Y)/hh[:,None]).gather(0,a.indices[None])[0]; ok=Vs[(k,)+w].all(0).reshape(-1)&mb.reshape(-1); sh=(b,b); Z_[0][w]=(zz*ok).reshape(sh); Z_[1][w]=(tt*ok).reshape(sh); Z_[2][w]=(gg*ok).reshape(sh); Z_[3][w]=n; Kb[w]=kk[a.indices].reshape(sh)
        O[s]=(Z_[0],Z_[1],Kb,Z_[2],Z_[3])
    return O
def kand(O,por=6.):
    L=[]
    for s,(Z,T,K,G,Nk) in O.items():
        a=torch.minimum(Z.abs(),T.abs()); r=int(3*s); m=F.max_pool2d(a[None,None],2*r+1,1,r)[0,0]; q=torch.nonzero((a>=por)&(a>=m))
        for y,x in q.tolist(): L.append((s,y,x,float(Z[y,x]),float(T[y,x]),int(K[y,x]),float(G[y,x]),int(Nk[y,x])))
    return L

def poisk2(R0,V0,lo,M,Hs,sc=(1.,2.,4.),nbl=4,m=2,dl=6.,tau=(.5,.5,.4),minn=3):
    """kak poisk, no u kadrov po odnu storonu stupen'ki razreshen svoj malyj sdvig i svoya rezkost' v kazhdoj tochke"""
    N,H,W=R0.shape; v0=V0.float(); O={}; dv=R0.device; A0=torch.tensor(meshayut(lo,None,m),device=dv); Dl=torch.tensor((np.abs((lo[:,None]-lo[None]+180)%360-180)<=dl).astype(np.float32),device=dv)
    for s in sc:
        nv=gau(v0,s); S=gau(R0*v0,s)/nv.clamp(min=.05); Vs=(nv>.7)&M; S=S*Vs; gy=torch.zeros_like(S); gx=torch.zeros_like(S); gy[:,1:-1]=(S[:,2:]-S[:,:-2])/2; gx[:,:,1:-1]=(S[:,:,2:]-S[:,:,:-2])/2; lp=torch.zeros_like(S); lp[:,1:-1,1:-1]=S[:,2:,1:-1]+S[:,:-2,1:-1]+S[:,1:-1,2:]+S[:,1:-1,:-2]-4*S[:,1:-1,1:-1]
        C=kov(S,Vs,.01); b=H//nbl; Z_=[torch.zeros(H,W,device=dv) for _ in range(4)]; Kb=torch.zeros(H,W,dtype=torch.long,device=dv)
        for i in range(nbl):
            for j in range(nbl):
                w=(slice(i*b,(i+1)*b),slice(j*b,(j+1)*b)); mb=M[w]
                if mb.sum()<200: continue
                d=(Vs[(slice(None),)+w]&mb[None]).sum((1,2)).float()/mb.sum(); k=torch.nonzero(d>.97)[:,0]; n=len(k)
                if n<9: continue
                X=S[(k,)+w].reshape(n,-1); Ci=obr(C[k][:,k]); A=A0[:,k]; e,U=torch.linalg.eigh((A@Ci@A.T).double()); g=e>e.max()*1e-6; Q=(U[:,g]@torch.diag(1/e[g])@U[:,g].T).float(); P=Ci-Ci@A.T@Q@A@Ci; na=int(g.sum()); PX=P@X; q=(X*PX).sum(0).clamp(min=1e-9); h=Hs[:,k]; D=Dl[k][:,k]; n1=(((h@D)>0)*(1-h)).sum(1); n2=((((1-h)@D)>0)*h).sum(1); g=(n1>=minn)&(n2>=minn)
                if not g.any() or n-na<6: continue
                kk=torch.nonzero(g)[:,0]; G3=[z[(k,)+w].reshape(n,-1) for z in (gy,gx,lp)]; best=None
                for a in kk.tolist():
                    hh=Hs[a,k]; Ph=P@hh; a00=(hh@Ph).clamp(min=1e-9); U3=[hh[:,None]*z for z in G3]; PU=[P@z for z in U3]; a0=torch.stack([(hh[:,None]*z).sum(0) for z in PU],1); B=torch.stack([(z*PX).sum(0) for z in U3],1); b0=hh@PX; AA=torch.stack([torch.stack([(U3[p]*PU[r]).sum(0) for r in range(3)],-1) for p in range(3)],-2); AA=AA+torch.diag(torch.tensor([1/t**2 for t in tau],device=dv)); L=torch.linalg.cholesky(AA+1e-6*torch.eye(3,device=dv)); y0=torch.linalg.solve_triangular(L,a0[...,None],upper=False)[...,0]; yb=torch.linalg.solve_triangular(L,B[...,None],upper=False)[...,0]; vv=(a00-(y0**2).sum(1)).clamp(min=a00*.02); ga=(b0-(y0*yb).sum(1))/vv; z=ga*torch.sqrt(vv); res=(q-(yb**2).sum(1)-z**2).clamp(min=1e-9)/(n-na-4); t=z/torch.sqrt(res); u=torch.minimum(z.abs(),t.abs())
                    if best is None: best=[u,z,t,ga,torch.full_like(u,a)]
                    else:
                        r=u>best[0]; best=[torch.where(r,p_,q_) for p_,q_ in zip([u,z,t,ga,torch.full_like(u,a)],best)]
                ok=Vs[(k,)+w].all(0).reshape(-1)&mb.reshape(-1); sh=(b,b)
                for c in range(3): Z_[c][w]=(best[c+1]*ok).reshape(sh)
                Z_[3][w]=n; Kb[w]=best[4].long().reshape(sh)
        O[s]=(Z_[0],Z_[1],Kb,Z_[2],Z_[3])
    return O
def gruppy_prol(dn,raz=8.):
    o=np.argsort(dn); g=np.zeros(len(dn),int); c=0
    for a,b in zip(o[:-1],o[1:]):
        if dn[b]-dn[a]>raz: c+=1
        g[b]=c
    return g

def poisk3(R0,V0,lo,M,Hs,sc=(1.,2.,4.),nbl=4,m=2,dl=6.,tau=(.5,.5,.4),minn=3,ncl=6):
    """obelenie otdel'no dlya klassov rel'efa: spokojnye mesta ne rasplachivayutsya za krutye"""
    N,H,W=R0.shape; v0=V0.float(); O={}; dv=R0.device; A0=torch.tensor(meshayut(lo,None,m),device=dv); Dl=torch.tensor((np.abs((lo[:,None]-lo[None]+180)%360-180)<=dl).astype(np.float32),device=dv); I3=torch.eye(3,device=dv); RI=torch.diag(torch.tensor([1/t**2 for t in tau],device=dv))
    for s in sc:
        nv=gau(v0,s); S=gau(R0*v0,s)/nv.clamp(min=.05); Vs=(nv>.7)&M; S=S*Vs; vf=Vs.float(); nn=vf.sum(0).clamp(min=1); gy=torch.zeros_like(S); gx=torch.zeros_like(S); gy[:,1:-1]=(S[:,2:]-S[:,:-2])/2; gx[:,:,1:-1]=(S[:,:,2:]-S[:,:,:-2])/2; lp=torch.zeros_like(S); lp[:,1:-1,1:-1]=S[:,2:,1:-1]+S[:,:-2,1:-1]+S[:,1:-1,2:]+S[:,1:-1,:-2]-4*S[:,1:-1,1:-1]
        act=torch.sqrt(gau((((gy**2+gx**2)*vf).sum(0)/nn)[None],2.)[0]+.02*gau(((S**2).sum(0)/nn)[None],2.)[0]); b=H//nbl; Zo=[torch.zeros(H*W,device=dv) for _ in range(4)]; Kb=torch.zeros(H*W,dtype=torch.long,device=dv)
        fr=F.avg_pool2d((Vs&M[None]).float()[:,None],b)[:,0]/F.avg_pool2d(M.float()[None,None],b)[0].clamp(min=1e-3); ob=F.avg_pool2d(M.float()[None,None],b)[0,0]*b*b>=200; pat={}
        for i in range(nbl):
            for j in range(nbl):
                if ob[i,j]: pat.setdefault(tuple(torch.nonzero(fr[:,i,j]>.97)[:,0].tolist()),[]).append((i,j))
        al=torch.zeros(H,W,dtype=torch.bool,device=dv); g0=M&(nn>=9); 
        if g0.sum()<2000: O[s]=None; continue
        gr_=torch.quantile(act[g0][torch.randint(0,int(g0.sum()),(20000,),device=dv)],torch.linspace(0,1,ncl+1,device=dv)[1:-1]); cl=torch.bucketize(act,gr_); CC=[]
        for c in range(ncl): CC.append(kov(S,Vs&(cl==c)[None],.01))
        Sf,Gy,Gx,Lf,Vf=[z.reshape(N,-1) for z in (S,gy,gx,lp,Vs)]; clf=cl.reshape(-1); Mf=M.reshape(-1)
        for ks,bl in pat.items():
            n=len(ks)
            if n<9: continue
            k=torch.tensor(ks,device=dv); mk=torch.zeros(H,W,dtype=torch.bool,device=dv)
            for i,j in bl: mk[i*b:(i+1)*b,j*b:(j+1)*b]=True
            mk=mk.reshape(-1)&Mf&Vf[k].all(0); A=A0[:,k]; h_=Hs[:,k]; D=Dl[k][:,k]; n1=(((h_@D)>0)*(1-h_)).sum(1); n2=((((1-h_)@D)>0)*h_).sum(1); kk=torch.nonzero((n1>=minn)&(n2>=minn))[:,0]
            if len(kk)==0: continue
            for c in range(ncl):
                ix=torch.nonzero(mk&(clf==c))[:,0]
                if len(ix)<30: continue
                Ci=obr(CC[c][k][:,k]); e,U=torch.linalg.eigh((A@Ci@A.T).double()); g=e>e.max()*1e-6; Q=(U[:,g]@torch.diag(1/e[g])@U[:,g].T).float(); P=Ci-Ci@A.T@Q@A@Ci; na=int(g.sum()); X=Sf[k][:,ix]; PX=P@X; q=(X*PX).sum(0); G3=[z[k][:,ix] for z in (Gy,Gx,Lf)]; best=None
                for a in kk.tolist():
                    hh=Hs[a,k]; Ph=P@hh; a00=(hh@Ph).clamp(min=1e-9); U3=[hh[:,None]*z for z in G3]; PU=[P@z for z in U3]; a0=torch.stack([z.T@hh for z in PU],1); B=torch.stack([(z*PX).sum(0) for z in U3],1); b0=hh@PX; AA=torch.stack([torch.stack([(U3[p]*PU[r]).sum(0) for r in range(3)],-1) for p in range(3)],-2)+RI; L=torch.linalg.cholesky(AA+1e-6*I3); y0=torch.linalg.solve_triangular(L,a0[...,None],upper=False)[...,0]; yb=torch.linalg.solve_triangular(L,B[...,None],upper=False)[...,0]; vv=(a00-(y0**2).sum(1)).clamp(min=a00*.02); ga=(b0-(y0*yb).sum(1))/vv; z=ga*torch.sqrt(vv); res=(q-(yb**2).sum(1)-z**2).clamp(min=1e-9)/max(1,n-na-4); t=z/torch.sqrt(res); u=torch.minimum(z.abs(),t.abs())
                    if best is None: best=[u,z,t,ga,torch.full_like(u,a)]
                    else:
                        r=u>best[0]; best=[torch.where(r,p_,q_) for p_,q_ in zip([u,z,t,ga,torch.full_like(u,a)],best)]
                Zo[0][ix]=best[1]; Zo[1][ix]=best[2]; Zo[2][ix]=best[3]; Zo[3][ix]=float(n); Kb[ix]=best[4].long()
        O[s]=(Zo[0].reshape(H,W),Zo[1].reshape(H,W),Kb.reshape(H,W),Zo[2].reshape(H,W),Zo[3].reshape(H,W))
    return O
