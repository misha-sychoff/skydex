# N343 fiz343.py : kub odnoj yacheiki na videokarte, stopki "vse krome", yadro 7x7, ostatki, soglasovannyj fil'tr
import sys,json,numpy as np,torch,torch.nn.functional as F,time
sys.path.insert(0,'/content/ps'); import ps1kub as K
BN='grizy'; dev='cuda'
def rast(E,H,W):
    """shum iz redkoj setki (shag 16) na vse pikseli"""
    n,a,b=E.shape; G=F.interpolate(E[:,None],size=((a-1)*16+1,(b-1)*16+1),mode='bilinear',align_corners=True); return F.pad(G,(0,max(0,W-G.shape[3]),0,max(0,H-G.shape[2])),mode='replicate')[:,0,:H,:W]
class Kub:
    def __init__(s,nm,vlozh=None,kad=None,g2=1):
        Q,V,E,C,m=K.chit(nm,'QVEC',kad); s.kad=m['kad'] if kad is None else [m['kad'][i] for i in kad]; s.m=m; s.N=len(s.kad); q=torch.from_numpy(Q.copy()).to(dev); s.bad=q==-32768; s.H,s.W=q.shape[1:]
        s.E=torch.from_numpy(E).float().to(dev); s.q=q; s.b=torch.tensor([BN.index(k['f']) for k in s.kad],device=dev); s.t=torch.tensor([k['mjd'] for k in s.kad],dtype=torch.float64,device=dev); s.see=torch.tensor([k['see'] for k in s.kad],device=dev).float(); s.myag=torch.from_numpy((V>>4).copy()).to(dev); s.C=torch.from_numpy(C.copy()).to(dev); s.am=torch.tensor([k.get('am',1.) for k in s.kad],device=dev).float(); s.c=torch.ones(s.N,device=dev); s.dob=vlozh
    def sig(s,i): return rast(s.E[i:i+1],s.H,s.W)[0]*s.c[i]
    def x(s,i):
        """potok mkYan na piksel', shum, godnost'"""
        g=rast(s.E[i:i+1],s.H,s.W)[0]; y=torch.sinh(s.q[i].float()/20.)*2.*g
        if s.dob is not None:
            for a,b,p in s.dob.get(i,()): y[a:a+p.shape[0],b:b+p.shape[1]]+=p
        return y*s.c[i],g*s.c[i],~s.bad[i]
    def stopki(s,klip=True):
        s._stopki(); s.ostr=torch.zeros(s.N,dtype=torch.bool,device=dev); s.Z0=torch.zeros_like(s.S0); s.Z1=torch.zeros_like(s.S0)
        for k in range(5):
            I=torch.nonzero(s.b==k)[:,0]
            if len(I)<6: continue
            n=max(4,int(len(I)*.4)); J=I[torch.argsort(s.see[I])[:n]]; s.ostr[J]=True
            for i in J.tolist(): w,y=s.vklad(i); s.Z0[k]+=w; s.Z1[k]+=w*y
    def _stopki(s):
        """po kazhdomu fil'tru: summy vesov i znachenij; dlya 'vse krome' vychitaem vklad"""
        s.S0=torch.zeros(5,s.H,s.W,device=dev); s.S1=s.S0.clone(); s.med=s.S0.clone(); s.nb=[int((s.b==k).sum()) for k in range(5)]
        for k in range(5):
            I=torch.nonzero(s.b==k)[:,0].tolist()
            if not I: continue
            A=torch.stack([torch.where(g,y,torch.nan) for y,_,g in (s.x(i) for i in I)]); s.med[k]=torch.nan_to_num(torch.cat([torch.nanmedian(A[:,a:a+256],0).values for a in range(0,s.H,256)],0)); 
            del A
            for i in I: w,y=s.vklad(i); s.S0[k]+=w; s.S1[k]+=w*y
    def vklad(s,i):
        """ves i znachenie pikselya kadra v stopke; grubye vybrosy (kosm. chasticy, sledy) ne puskaem"""
        y,g,ok=s.x(i); m=s.med[s.b[i]]; d=(y-m).abs(); ok=ok&(d<6*torch.sqrt(g*g+(.15*m.clamp(min=0))**2)); w=ok.float()/(g*g); return w,torch.where(ok,y,0.)
    def okno(s,i,dt):
        """kadry togo zhe fil'tra blizhe dt sutok k kadru i (ih ubiraem iz stopki)"""
        return torch.nonzero((s.b==s.b[i])&((s.t-s.t[i]).abs()<=dt))[:,0].tolist()
    def shablon(s,i,dt=.02,ubr=None,ostr=False):
        k=int(s.b[i]); S0,S1=(s.Z0[k].clone(),s.Z1[k].clone()) if ostr else (s.S0[k].clone(),s.S1[k].clone())
        for j in (s.okno(i,dt) if ubr is None else ubr):
            if ostr and not bool(s.ostr[j]): continue
            w,y=s.vklad(j); S0-=w; S1-=w*y
        ok=S0>1e-6*S0.max(); T=torch.where(ok,S1/S0.clamp(min=1e-12),0.); return T,torch.where(ok,1/S0.clamp(min=1e-12),torch.inf),ok
    def kalib(s,r=3):
        """otnositel'naya yarkost' kadrov po zvezdam (summy 7x7, chtoby shirina izobrazheniya ne meshala)"""
        ker=torch.ones(1,1,2*r+1,2*r+1,device=dev)
        for i in range(s.N):
            y,g,ok=s.x(i); M=s.med[s.b[i]]; a=F.conv2d((y*ok)[None,None],ker,padding=r)[0,0]; b=F.conv2d((M*ok)[None,None],ker,padding=r)[0,0]; n=F.conv2d((~ok).float()[None,None],ker,padding=r)[0,0]; sg=g*(2*r+1); mx=F.max_pool2d(M[None,None],2*r+1,1,r)[0,0]; j=(M==mx)&(n==0)&(b>60*sg)&(b<2e4)
            if int(j.sum())>=12: s.c[i]/=torch.median(a[j]/b[j]).clamp(.3,3.)
def smesch(T,R=3): return torch.stack([torch.roll(T,(a,b),(0,1)) for a in range(-R,R+1) for b in range(-R,R+1)])
class Podgonka:
    """y_i ~ yadro*T + cvetnoj sdvig + fon; regiony rr x rr"""
    def __init__(s,ku,R=3,rr=2): s.k=ku; s.R=R; s.rr=rr
    def obe(s,i,dt=.02,ubr=None):
        """predskazanie iz polnoj stopki, a u yarkih zvezd iz ostroj"""
        d=s(i,dt,ubr); s.p1=s.p
        if float(s.k.Z0[int(s.k.b[i])].max())<=0: d['D']=torch.zeros_like(d['M']); return d
        e=s(i,dt,ubr,True); s.p2=s.p; s.p=s.p1
        a=F.max_pool2d(d['T'][None,None]/d['g'],5,1,2)[0,0]; a=((a-5)/20).clamp(0,1)*e['ok'].float(); d['D']=torch.where(e['ok'],e['M']-d['M'],0.); d['M1']=d['M']; d['M']=d['M']+a*d['D']; d['vM']=(1-a)**2*d['vM']+a**2*torch.where(e['ok'],e['vM'],0.); return d
    def __call__(s,i,dt=.02,ubr=None,ostr=False):
        ku=s.k; y,g,ok=ku.x(i); T,vT,oT=ku.shablon(i,dt,ubr,ostr); R=s.R; k=int(ku.b[i]); pol=torch.ones_like(oT); pol[:R]=0;pol[-R:]=0;pol[:,:R]=0;pol[:,-R:]=0
        oD=F.max_pool2d((~oT).float()[None,None],2*R+1,1,R)[0,0]==0; A=smesch(T,R); ca=ku.med[min(k+1,4)]-ku.med[max(k-1,0)]; ca=torch.where(ku.med[k]>0,ca,0.); gx=(torch.roll(ca,-1,1)-torch.roll(ca,1,1))/2; gy=(torch.roll(ca,-1,0)-torch.roll(ca,1,0))/2; B=torch.cat([A,gx[None],gy[None],torch.ones_like(T)[None]]); M=torch.zeros_like(T); godn=ok&oD&pol; H,W=T.shape; kk=[]
        sv=T>8*g; rnd=torch.rand_like(T)<.03
        for a in range(s.rr):
            for b in range(s.rr):
                # region s zahvatom sosedej, chtoby zvezd hvatilo
                ya,yb,xa,xb=a*H//s.rr,(a+1)*H//s.rr,b*W//s.rr,(b+1)*W//s.rr; z=slice(max(0,ya-100),min(H,yb+100)),slice(max(0,xa-100),min(W,xb+100)); j=(godn&(sv|rnd))[z]; D=B[(slice(None),*z)][:,j]; yy=y[z][j]; w=1/(g[z][j]**2+(.03*T[z][j].clamp(min=0))**2)
                if D.shape[1]<500: M[ya:yb,xa:xb]=T[ya:yb,xa:xb]; kk.append(None); continue
                for it in range(2):
                    Nm=(D*w)@D.T; Nm+=torch.diag(torch.cat([torch.full((len(A),),1e-4*float(Nm.diagonal()[:len(A)].mean()),device=dev),torch.zeros(3,device=dev)])+1e-9*Nm.diagonal()); p=torch.linalg.solve(Nm.double(),((D*w)@yy).double()).float(); r=(yy-p@D)*torch.sqrt(w); w=w*(r.abs()<5)
                M[ya:yb,xa:xb]=torch.einsum('k,khw->hw',p,B[:,ya:yb,xa:xb]); kk.append(p)
        p=next((q for q in kk if q is not None),None); s.p=p; vM=F.conv2d(torch.nan_to_num(vT,posinf=0.)[None,None],(p[:len(A)].view(1,1,2*R+1,2*R+1)**2),padding=R)[0,0] if p is not None else vT
        return dict(y=y,g=g,M=M,vM=vM,ok=godn,T=T)
def psf(fwhm,n=7,be=3.):
    """Moffat na setke 1", usrednennyj po pikselyu"""
    a=fwhm/2/np.sqrt(2**(1/be)-1); o=5; c=n//2; v=(np.arange(n*o)+.5)/o-c-.5; X,Y=np.meshgrid(v,v); p=(1+(X*X+Y*Y)/a**2)**-be; p=p.reshape(n,o,n,o).mean((1,3)); return p/p.sum()
def filtr(r,var,ok,P):
    """luchshaya ocenka potoka tochki i ee znachimost' v kazhdom pikselle"""
    P=torch.as_tensor(P,dtype=torch.float32,device=dev)[None,None]; w=torch.where(ok,1/var,0.); a=F.conv2d((w*r)[None,None],P,padding=P.shape[-1]//2)[0,0]; b=F.conv2d(w[None,None],P*P,padding=P.shape[-1]//2)[0,0]; b0=F.conv2d((1/var)[None,None],P*P,padding=P.shape[-1]//2)[0,0]; good=b>.6*b0; return torch.where(good,a/b.clamp(min=1e-20),0.),torch.where(good,a/torch.sqrt(b.clamp(min=1e-20)),0.),torch.where(good,1/torch.sqrt(b.clamp(min=1e-20)),torch.inf)
