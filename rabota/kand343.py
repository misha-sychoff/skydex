# N343 kand343.py : sobytiya na odin sezon i dol'she (sverhnovye, novye zvezdy, propazhi) po "sidam mesta"; vnutri kazhdoj yacheiki vlozheny iskusstvennye sobytiya
# python3 kand343.py <papka kubov> <papka vyhoda> [K]   - sledit za papkoj i schitaet novye yacheiki
import sys,os,json,time,glob,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/content/ps'); import fiz343 as FZ,sid343 as SD,ekz343 as EK,ps1kub as K
dev=FZ.dev
def podg(r,var,ok,P,n=9):
    """v kazhdom pikselle: tochka + postoyannyj fon v okne n x n. potok, oshibka"""
    P=torch.as_tensor(P,dtype=torch.float32,device=dev); m=(n-P.shape[0])//2; P=F.pad(P,(m,m,m,m))[None,None] if m>0 else P[None,None]; o=torch.ones_like(P); w=torch.where(ok,1/var,0.); cv=lambda a,k:F.conv2d(a[None,None],k,padding=n//2)[0,0]
    sw=cv(w,o); swr=cv(w*r,o); wP=cv(w,P); wPP=cv(w,P*P); wPr=cv(w*r,P); det=(sw*wPP-wP**2).clamp(min=1e-30); a=(sw*wPr-wP*swr)/det; e=torch.sqrt(sw/det); nn=cv(ok.float(),o); cent=cv(ok.float(),F.pad(torch.ones(1,1,3,3,device=dev),((n-3)//2,)*4)); good=(nn>.7*n*n)&(cent>=8); return torch.where(good,a,0.),torch.where(good,e,torch.inf)
def vlozhit2(ku,rng,nsn=70,nzv=50):
    """70 vspyshek tipa sverhnovoj (lyuboe mesto / ryadom s galaktikoj / u yarkoj zvezdy), 50 zvezd menyayut blesk na sezon ili s sezona i navsegda"""
    kad=ku.kad; H,W,N=ku.H,ku.W,ku.N; D={i:[] for i in range(N)}; L=[]; t=np.array([k['mjd'] for k in kad]); sz,no=sezony(t); gn=navedeniya(kad); m=ku.med; s0=torch.stack([1/torch.sqrt(ku.S0[c].median().clamp(min=1e-12)) for c in range(5)]); sn=(m/s0[:,None,None]).max(0).values; z=F.max_pool2d(sn[None,None],5,1,2)[0,0]; br=torch.nonzero((sn==z)&(sn>300)).cpu().numpy(); ist=torch.nonzero((sn==z)&(sn>8)&(sn<200)).cpu().numpy(); zv=torch.nonzero((sn==z)&(sn>30)&(sn<1500)).cpu().numpy(); SZ=[a for a in range(sz.max()+1) if (sz==a).sum()>=5 and len(set(gn[sz==a]))>=2]; med=m.cpu().numpy()
    if not SZ: return D,L
    def svob(y,x): return 25<y<H-25 and 25<x<W-25 and all((y-e['y'])**2+(x-e['x'])**2>22**2 for e in L)
    def dob(i,y,x,f):
        a,b=int(round(y)),int(round(x)); p=EK.zvezda(kad[i]['see'],x-b,y-a); q=f*p; n=13; k=kad[i]; q=q+rng.normal(0,1,q.shape)*np.sqrt(np.abs(q)*k['k']/max(k['gain'],.3)); D[i].append((a-6,b-6,torch.tensor(q,dtype=torch.float32,device=dev)))
    for j in range(nsn):
        kl=('lyuboe','lyuboe','u_istochnika','u_yarkoj')[j%4]
        for _ in range(60):
            if kl=='lyuboe' or (kl=='u_yarkoj' and not len(br)) or (kl=='u_istochnika' and not len(ist)): y,x=rng.uniform(26,H-26),rng.uniform(26,W-26)
            elif kl=='u_yarkoj': q=br[rng.integers(len(br))]; r,a=rng.uniform(4,12),rng.uniform(0,6.283); y,x=q[0]+r*np.sin(a),q[1]+r*np.cos(a)
            else: q=ist[rng.integers(len(ist))]; r,a=abs(rng.normal(0,1.5)),rng.uniform(0,6.283); y,x=q[0]+r*np.sin(a),q[1]+r*np.cos(a)
            if svob(y,x): break
        else: continue
        a=int(SZ[rng.integers(len(SZ))]); I=np.flatnonzero(sz==a); t0=rng.uniform(t[I].min()-10,t[I].max()-5); up=rng.uniform(8,25); dn=rng.uniform(20,120); mg=rng.uniform(18.5,23.2); cvet=rng.normal(.15,.3)
        for i in range(N):
            d=t[i]-t0; f=np.exp(-(d/up)**2) if d<0 else np.exp(-d/dn)
            if f<.02: continue
            b='grizy'.index(kad[i]['f']); dob(i,y,x,10**(.4*(23.9-mg))*f*10**(.4*cvet*(b-2)))
        L.append(dict(v='sn',kl=kl,y=y,x=x,i=a,mag=mg))
    for j in range(nzv):
        if not len(zv): break
        for _ in range(60):
            q=zv[rng.integers(len(zv))]; y,x=q[0]+rng.normal(0,.15),q[1]+rng.normal(0,.15)
            if svob(y,x): break
        else: continue
        a=int(SZ[rng.integers(len(SZ))]); nav=rng.random()<.4; I=np.flatnonzero(sz>=a if nav else sz==a); am=float(rng.choice([-1,-1,-.6,-.4,.4,.7,1.5])); pk=med[:,q[0],q[1]]/np.array([EK.zvezda(1.25,0,0)[6,6]]*5)
        for i in I: b='grizy'.index(kad[i]['f']); dob(int(i),y,x,am*max(pk[b],0.))
        L.append(dict(v='zv',kl='navsegda' if nav else 'sezon',y=y,x=x,i=a,mag=float(23.9-2.5*np.log10(max(pk.max(),.01))),am=am))
    return D,L
def sezony(t):
    o=np.argsort(t); sz=np.zeros(len(t),int); no=np.zeros(len(t),int); a=b=0
    for i,j in zip(o[:-1],o[1:]):
        a+=t[j]-t[i]>90; b+=t[j]-t[i]>.4; sz[j]=a; no[j]=b
    return sz,no
def navedeniya(kad):
    """nomer navedeniya: to zhe pole I tot zhe povorot kamery = te zhe pikseli matricy. perekrestnye pomehi i goryachie pikseli povtoryayutsya vnutri takoj pary, nebo net"""
    import re; D={}; o=[]
    for k in kad: m=re.search(r'ps1_\d+_\d+',k.get('reg','')); q=(m.group(0) if m else k.get('reg','')[:30],int(round(k.get('pa',0.)/3.))); o.append(D.setdefault(q,len(D)))
    return np.array(o)
def epohi(ti,mx=11):
    """gruppy nochej vnutri sezona (razryv > 2.5 sut), ne bol'she mx"""
    g=np.diff(ti); ep=np.r_[0,np.cumsum(g>2.5)]
    while ep.max()+1>mx: k=np.flatnonzero(np.diff(ep)>0); j=k[np.argmin(g[k])]; ep[j+1:]-=1
    return ep
SDV=[(a*.2,b*.2) for a in range(-4,5) for b in range(-4,5)]
def moffat(fw,n=11,be=3.):
    """[49.., n, n] tochka na setke sdvigov SDV, usrednennaya po pikselyu (5x5 podpikselej)"""
    a=fw/2/np.sqrt(2**(1/be)-1); o=5; v=(np.arange(n*o)+.5)/o-n//2-.5; X,Y=np.meshgrid(v,v); q=[]
    nor=((1+((X)**2+(Y)**2)/a**2)**-be).mean()*n*n
    for dy,dx in SDV: q.append(((1+((X-dx)**2+(Y-dy)**2)/a**2)**-be).reshape(n,o,n,o).mean((1,3))/nor)
    return np.array(q,np.float32)
def shtampy(s,Fm,y,x,zn,okn,gn,h=10):
    """kanaly: stopka | ostatok v okne | luchshee navedenie | ostal'nye navedeniya okna | vse kadry vne okna | chi2 okna | myagkie flagi.  okn - [kadry, kandidaty] bool"""
    N=s.N; n=len(y); g=torch.arange(-h,h+1,device=dev); Y=(y[:,None,None]+g[:,None]).clamp(0,s.H-1).expand(-1,2*h+1,2*h+1); X=(x[:,None,None]+g[None,:]).clamp(0,s.W-1).expand(-1,2*h+1,2*h+1); G=sorted(set(gn.tolist())); z=lambda *k:torch.zeros(*k,2*h+1,2*h+1,device=dev); A=z(len(G),n); B=z(len(G),n); A0,B0,C,K_,M_=z(n),z(n),z(n),z(n),z(n)
    for i in range(N):
        ok=s.ok[i][Y,X]; S=s.S[i][Y,X].float()*s.g[i]; u=torch.where(ok,s.u[i][Y,X].float(),0.); q=torch.where(ok,1/S**2,0.); v=okn[i][:,None,None].float(); j=G.index(int(gn[i])); A[j]+=v*q*u*S; B[j]+=v*q; A0+=(1-v)*q*u*S; B0+=(1-v)*q; C+=v*u.clamp(-8,8)**2; K_+=v*ok; M_+=v*s.ku.myag[i][Y,X].float()/15
    O=z(n,7); e=1e-20; z_=zn[:,None,None].float(); O[:,0]=torch.asinh(s.Tr[Y,X]/s.g.median()*2)/4; O[:,1]=z_*A.sum(0)/torch.sqrt(B.sum(0).clamp(min=e))/10; V=z_[None]*A/torch.sqrt(B.clamp(min=e)); c=V[:,:,h-1:h+2,h-1:h+2].mean((2,3)); k=c.argmax(0); I=torch.arange(n,device=dev); O[:,2]=V[k,I]/10; A2=A.sum(0)-A[k,I]; B2=B.sum(0)-B[k,I]; O[:,3]=z_*A2/torch.sqrt(B2.clamp(min=e))/10; O[:,4]=z_*A0/torch.sqrt(B0.clamp(min=e))/10; O[:,5]=C/K_.clamp(min=1)/4; O[:,6]=M_/okn.float().sum(0).clamp(min=1)[:,None,None]
    return O.clamp(-4,6).half().cpu().numpy()
def nebo(kad,y,x,g=4):
    x0,y0=kad[0]['crpix']; c=(g+1)/2; xi=-(g*x+c-x0)*.25/3600*np.pi/180; et=(g*y+c-y0)*.25/3600*np.pi/180; D0=np.radians(kad[0]['crval'][1]); rho=np.maximum(np.hypot(xi,et),1e-12); c_=np.arctan(rho); de=np.arcsin(np.cos(c_)*np.sin(D0)+et*np.sin(c_)*np.cos(D0)/rho); ra=kad[0]['crval'][0]+np.degrees(np.arctan2(xi*np.sin(c_),rho*np.cos(D0)*np.cos(c_)-et*np.sin(D0)*np.sin(c_))); return ra%360,np.degrees(de)
SNT=None
def mesta(kad,H,W,g):
    """izvestnye sverhnovye (spisok /content/sn/sn.csv) vnutri yacheiki: nomer stroki, y, x. poisku eti mesta ne soobshchayutsya"""
    global SNT
    if SNT is None:
        try: import csv; R=list(csv.DictReader(open('/content/sn/sn.csv'))); SNT=(np.array([float(r['ra']) for r in R]),np.array([float(r['de']) for r in R]))
        except Exception: SNT=(np.zeros(0),np.zeros(0))
    ra,de=SNT; R0,D0=map(np.radians,kad[0]['crval']); x0,y0=kad[0]['crpix']; r,d=np.radians(ra),np.radians(de); q=np.sin(D0)*np.sin(d)+np.cos(D0)*np.cos(d)*np.cos(r-R0); k=.25/3600*np.pi/180; c=(g+1)/2
    with np.errstate(all='ignore'): xi=np.cos(d)*np.sin(r-R0)/q; et=(np.cos(D0)*np.sin(d)-np.sin(D0)*np.cos(d)*np.cos(r-R0))/q
    x=(x0-xi/k-c)/g; y=(y0+et/k-c)/g; j=np.flatnonzero((q>.9)&(x>8)&(x<W-9)&(y>8)&(y<H-9)); return j,y[j],x[j]
def obrabot(nm,vyh,KK=12,por=7.,vlozh=True,mk=3000):
    t0=time.time(); rng=np.random.default_rng(sum(map(ord,nm.split('/')[-1]))); D,L={},[]
    if vlozh: ku=FZ.Kub(nm); ku.stopki(); D,L=vlozhit2(ku,rng); del ku
    s=SD.Sid(nm,K=KK,dt=200.,vlozh=D); N,H,W=s.N,s.H,s.W; t=s.tt.cpu().numpy(); sz,no=sezony(t); kad=s.ku.kad; gn=navedeniya(kad); f=torch.zeros(N,H,W,dtype=torch.float16,device=dev); w=torch.zeros_like(f); kr=F.max_pool2d; GP=int(s.ku.m.get('g',4)); t1=time.time()
    for i in range(N):
        S=s.S[i].float()*s.g[i]; ok=s.ok[i]; ok2=ok.clone(); ok2[:4]=ok2[-4:]=False; ok2[:,:4]=ok2[:,-4:]=False; a,e=podg(torch.where(ok,s.u[i].float()*S,0.),torch.where(ok,S**2,1e12),ok2,FZ.psf(float(s.ku.see[i]))); fin=torch.isfinite(e); z=(a/e)[fin&(s.Tr<1.5*s.g.median())][::7]; c=max(float(1.4826*z.abs().median()),.9) if len(z)>1000 else 1.; f[i]=torch.where(fin,a,0.).clamp(-6e4,6e4).half(); w[i]=torch.where(fin,1/(e*c),0.).clamp(max=6e4).half()
    sr=torch.stack([1/torch.sqrt(s.ku.S0[c].median().clamp(min=1e-12)) for c in range(5)]); sn=(s.T/sr[:,None,None]).max(0).values; Tp=kr(sn[None,None],3,1,1)[0,0]; Ty=kr(sn[None,None],15,1,7)[0,0]; Tr7=kr(s.Tr.clamp(min=0)[None,None],7,1,3)[0,0]; PS=torch.stack([torch.tensor(moffat(float(s.ku.see[i])),device=dev) for i in range(N)]); gr=torch.arange(-5,6,device=dev); VS=[]; SH=[]; LF=[]; LE=[]; nc0=0
    for a in range(sz.max()+1):
        I=np.flatnonzero(sz==a)
        if len(I)<4: continue
        I=I[np.argsort(t[I])]; ep=epohi(t[I]); G=ep.max()+1; A=torch.zeros(G+1,H,W,device=dev); B=torch.zeros_like(A); U=torch.zeros_like(A); M=torch.zeros_like(A)
        for i,e in zip(I,ep): wi=w[i].float(); zi=f[i].float()*wi; A[e+1]+=zi.clamp(-6,6)*wi; U[e+1]+=zi.clamp(-90,90)*wi; B[e+1]+=wi*wi; M[e+1]+=(wi>0).float()
        A,B,U,M=A.cumsum(0),B.cumsum(0),U.cumsum(0),M.cumsum(0); best={1:torch.full((H,W),-9.,device=dev),-1:torch.full((H,W),-9.,device=dev)}; okno={1:torch.zeros(H,W,dtype=torch.int16,device=dev),-1:torch.zeros(H,W,dtype=torch.int16,device=dev)}; WW=[(p,q) for p in range(G) for q in range(p+1,G+1) if ((ep>=p)&(ep<q)).sum()>=4]
        for j,(p,q) in enumerate(WW):
            b=B[q]-B[p]; S=torch.where((M[q]-M[p])>=4,(A[q]-A[p])/torch.sqrt(b.clamp(min=1e-20)),0.)
            for zn in (1,-1): m_=zn*S>best[zn]; best[zn]=torch.where(m_,zn*S,best[zn]); okno[zn][m_]=j
        if not WW: continue
        Pw=torch.tensor([p for p,q in WW],device=dev); Qw=torch.tensor([q for p,q in WW],device=dev); ept=torch.tensor(ep,device=dev); It=torch.tensor(I,device=dev); gI=gn[I]
        for zn in (1,-1):
            S=best[zn]; k=okno[zn].long(); gp,gq=Pw[k][None],Qw[k][None]; b=(B.gather(0,gq)-B.gather(0,gp))[0].clamp(min=1e-20); un=zn*(U.gather(0,gq)-U.gather(0,gp))[0]; fl=un/b; S2=S+1e-3*(un/torch.sqrt(b)).clamp(0,2000); m=kr(S2[None,None],5,1,2)[0,0]; q=torch.nonzero((S2==m)&(S>por)&(fl>.04*Tr7)); q=q[(q[:,0]>=12)&(q[:,0]<H-12)&(q[:,1]>=12)&(q[:,1]<W-12)]; q=q[torch.argsort(-S[q[:,0],q[:,1]])][:mk]; nc0+=len(q)
            for c0 in range(0,len(q),700):
                y,x=q[c0:c0+700,0],q[c0:c0+700,1]; kk=k[y,x]; ok_=(ept[:,None]>=Pw[kk][None])&(ept[:,None]<Qw[kk][None]); fy=f[It][:,y,x].float(); wy=w[It][:,y,x].float()*ok_; z=zn*fy*wy; cn=torch.zeros(len(y),device=dev); mn=torch.zeros_like(cn); gF=[]; gE=[]; gN=[]
                for g_ in np.unique(gI):
                    J=torch.tensor(np.flatnonzero(gI==g_),device=dev); zj,wj=z[J],wy[J]; As=(zj*wj).sum(0); Bs=(wj**2).sum(0); n_=(wj>0).sum(0); Sn=As/torch.sqrt(Bs.clamp(min=1e-20)); kx=zj.argmax(0,keepdim=True); A1=As-(zj*wj).gather(0,kx)[0]; B1=Bs-(wj**2).gather(0,kx)[0]; R=torch.where(n_>=2,torch.minimum(Sn,A1/torch.sqrt(B1.clamp(min=1e-20))*1.3)>2.8,Sn>4.5); cn+=R; mn+=R&(n_>=2); gF.append(torch.where(Bs>0,As/Bs.clamp(min=1e-20),0.)); gE.append(torch.where(Bs>0,1/torch.sqrt(Bs.clamp(min=1e-20)),torch.inf)); gN.append(n_)
                gF,gE,gN=torch.stack(gF),torch.stack(gE),torch.stack(gN); det=(gF>3*gE); nan=torch.tensor(float('nan'),device=dev); Ft=torch.nanmedian(torch.where(det,gF,nan),0).values.nan_to_num(0.); inf=gE<Ft/3.5; vid=inf&(gF>.3*Ft); ni,nd=inf.sum(0),vid.sum(0); z3=(z>3).sum(0)
                # forma: sdvig, profil', soglasie kadrov
                Y=(y[:,None,None]+gr[:,None]).expand(-1,11,11); X=(x[:,None,None]+gr[None,:]).expand(-1,11,11); ii=It[:,None,None,None]; oi=s.ok[ii,Y[None],X[None]]; r=torch.where(oi,s.u[ii,Y[None],X[None]].float(),0.); Sg=s.S[ii,Y[None],X[None]].float()*s.g[It][:,None,None,None]; v=(oi&ok_[:,:,None,None]).float()/Sg**2; st=zn*(r*Sg*v).sum(0)/v.sum(0).clamp(min=1e-20); wf=(wy**2); Pm=torch.einsum('ic,isyx->csyx',wf/wf.sum(0).clamp(min=1e-20),PS[It]); st_=st-torch.median(st.reshape(len(y),-1),1).values[:,None,None]; cs=(st_[:,None]*Pm).sum((2,3))/torch.sqrt((st_**2).sum((1,2))[:,None]*(Pm**2).sum((2,3))).clamp(min=1e-20); cc,js=cs.max(1); sd=torch.tensor(SDV,device=dev)[js]
                P=PS[It][:,js]; q_=oi.float()/Sg; am=(r*P*q_).sum((2,3))/((P*q_)**2).sum((2,3)).clamp(min=1e-20); mod=am[:,:,None,None]*P*q_; kv=(wy>0); h=lambda a:torch.nanmedian(torch.where(kv,a[...,2:9,2:9].mean((2,3)),nan),0).values; hi=h((r-mod)**2/(1+(.15*mod)**2)); hi0=h(r**2); flg=(s.ku.myag[ii,Y[None][...,4:7,4:7],X[None][...,4:7,4:7]].float().mean((2,3))/15*kv).sum(0)/kv.sum(0).clamp(min=1); nk=kv.sum(0)
                blz=torch.zeros(len(y),dtype=torch.bool,device=dev); yn,xn=y.cpu().numpy(),x.cpu().numpy(); mt=[]
                for e_ in L:
                    d_=np.hypot(yn-e_['y'],xn-e_['x']); j_=np.flatnonzero(d_<2.6)
                    for jj in j_: e_.setdefault('pr',[]).append((a,zn,int(yn[jj]),int(xn[jj]),[round(float(v_[jj]),2) for v_ in (S[y,x],cn,mn,cc,hi,hi0,sd[:,0],sd[:,1],flg,nk,z3)])); mt+=[(int(jj),e_)]
                kp=(mn>=1)&(z3>=2)&(cc>.45)&(hi<2.6)&(flg<.5)&(nk>=4); jj=torch.nonzero(kp)[:,0]
                if not len(jj): continue
                okn=torch.zeros(N,len(jj),dtype=torch.bool,device=dev); okn[It]=ok_[:,jj]; SH.append(shtampy(s,None,y[jj],x[jj],torch.full((len(jj),),zn,device=dev),okn,gn)); LF.append(f[:,y[jj],x[jj]].T.cpu().numpy()); LE.append(w[:,y[jj],x[jj]].T.cpu().numpy()); fa,wa=f[:,y[jj],x[jj]].float(),w[:,y[jj],x[jj]].float(); vn=(~okn)&(wa>0); B0=(wa**2*vn).sum(0).clamp(min=1e-20); fo=(fa*wa**2*vn).sum(0)/B0; so=1/torch.sqrt(B0); Fa=(fa*wa**2*okn).sum(0)/(wa**2*okn).sum(0).clamp(min=1e-20)
                cols=dict(y=y[jj],x=x[jj],S=S[y,x][jj],cn=cn[jj],mn=mn[jj],ni=ni[jj],nd=nd[jj],z3=z3[jj],cc=cc[jj],hi=hi[jj],hi0=hi0[jj],dy=sd[jj,0],dx=sd[jj,1],fl=flg[jj],n=nk[jj],F=Fa,Ft=Ft[jj],fo=fo,so=so,T=Tp[y,x][jj],Ty=Ty[y,x][jj],p=Pw[kk][jj],q=Qw[kk][jj]); cols={a_:b_.float().cpu().numpy() for a_,b_ in cols.items()}; tt_=t[I]; cols['a']=np.full(len(jj),a); cols['zn']=np.full(len(jj),zn); cols['t0']=np.array([tt_[ep>=p].min() for p in cols['p']]); cols['t1']=np.array([tt_[ep<q].max() for q in cols['q']]); cols['Tb']=s.T[:,y[jj],x[jj]].T.cpu().numpy(); cols['pik']=np.array([float(s.Tr[a_,b_]/s.Tr[max(0,a_-2):a_+3,max(0,b_-2):b_+3].max().clamp(min=1e-3)) for a_,b_ in zip(yn[jj.cpu().numpy()],xn[jj.cpu().numpy()])]); vi=np.full(len(jj),-1); obr={int(v_):i_ for i_,v_ in enumerate(jj.tolist())}
                for j_,e_ in mt:
                    zs=1 if e_.get('am',1.)>0 else -1; g_ok=(e_['v']=='sn' and zn>0 and a>=e_['i']) or (e_['v']=='zv' and e_['kl']=='sezon' and a==e_['i'] and zn==zs) or (e_['v']=='zv' and e_['kl']=='navsegda' and zn==(zs if a>=e_['i'] else -zs))
                    if j_ in obr: vi[obr[j_]]=L.index(e_) if g_ok else -2
                cols['vl']=vi; VS.append(cols)
        for e in L:
            if not (e['i']==a or (e['v']=='zv' and e['kl']=='navsegda' and a>=e['i'])): continue
            yy,xx=int(round(e['y'])),int(round(e['x'])); ist=np.array([sum(float(p.sum()) for y0,x0,p in D[int(i)] if y0<=yy<y0+13 and x0<=xx<x0+13 and abs(y0+6-e['y'])<1.1 and abs(x0+6-e['x'])<1.1) for i in I]); wi=w[It][:,yy,xx].float().cpu().numpy(); zi_=ist*wi; po={}
            for q_,z_ in zip(gI,zi_): po[int(q_)]=po.get(int(q_),0)+z_**2
            e.setdefault('dg',[]).append((a,round(float(np.sqrt((zi_**2).sum())),1),int((np.abs(zi_)>3).sum()),sum(v>20 for v in po.values()),len(set(gI.tolist()))))
    V={k:np.concatenate([c[k] for c in VS]) for k in VS[0]} if VS else {}
    mj,my,mx=mesta(kad,H,W,GP); yi=torch.tensor(np.round(my).astype(int),device=dev); xi_=torch.tensor(np.round(mx).astype(int),device=dev); M_=dict(M_j=mj,M_y=my,M_x=mx,M_f=f[:,yi,xi_].T.cpu().numpy(),M_w=w[:,yi,xi_].T.cpu().numpy(),M_T=Tp[yi,xi_].cpu().numpy())
    if VS: V['ra'],V['de']=nebo(kad,V['y'],V['x'],GP)
    nash=set(int(v) for v in V.get('vl',[]) if v>=0); Lo=[dict(v=e['v'],kl=e['kl'],mag=round(e['mag'],2),am=e.get('am',1.),i=e['i'],y=round(e['y'],1),x=round(e['x'],1),nash=j in nash,dg=e.get('dg'),pr=e.get('pr')) for j,e in enumerate(L)]
    meta=dict(nm=nm.split('/')[-1],y=s.ku.m['y'],N=N,K=s.K,g=GP,nc0=nc0,kad=[(round(float(k['mjd']),4),k['f'],int(g_),round(float(k['see']),2)) for k,g_ in zip(kad,gn)],sez=[(round(float(t[sz==a].min()),1),round(float(t[sz==a].max()),1),int((sz==a).sum())) for a in range(sz.max()+1)],L=Lo,sek=(round(t1-t0,1),round(time.time()-t0,1)))
    np.savez_compressed(vyh+'.ch.npz',meta=json.dumps(meta,default=float),S=np.concatenate(SH) if SH else np.zeros((0,7,21,21),np.float16),LF=np.concatenate(LF) if LF else np.zeros((0,N)),LE=np.concatenate(LE) if LE else np.zeros((0,N)),**M_,**{'v_'+k:v for k,v in V.items()}); os.replace(vyh+'.ch.npz',vyh); return nc0,len(V.get('y',[])),s
if __name__=='__main__':
    pk,pv=sys.argv[1:3]; KK=int(sys.argv[3]) if len(sys.argv)>3 else 12; os.makedirs(pv,exist_ok=True); pust=0
    while pust<60:
        F_=[f for p in pk.split(',') for f in sorted(glob.glob(p+'/*.npz'),key=os.path.getmtime) if not os.path.exists(f"{pv}/{os.path.basename(f)[:-4]}.npz") and not os.path.exists(f"{pv}/{os.path.basename(f)[:-4]}.npz.zanyato")][:1]
        if not F_: pust+=1; time.sleep(20); continue
        pust=0
        for f in F_:
            v=f"{pv}/{os.path.basename(f)[:-4]}.npz"
            if os.path.exists(v): continue
            try: os.close(os.open(v+'.zanyato',os.O_CREAT|os.O_EXCL))
            except FileExistsError: continue
            t0=time.time()
            try: a,b,s=obrabot(f,v,KK); del s; torch.cuda.empty_cache(); print(time.strftime('%H:%M:%S',time.gmtime()),os.path.basename(f),'kand',a,b,round(time.time()-t0),'s',flush=True)
            except Exception as e: print('OSHIBKA',f,repr(e)[:200],flush=True); np.savez(v,osh=repr(e)[:200]); torch.cuda.empty_cache()
