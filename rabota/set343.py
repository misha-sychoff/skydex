# N343 set343.py : set' predskazyvaet zakrytyj kadr po vsem ostal'nym kadram togo zhe mesta
import sys,os,json,time,glob,threading,queue,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,'/content/ps'); import ps1kub as K,fiz343 as FZ
dev='cuda'; BN='grizy'
def paral(mjd,ra,de,lon=-156.2559,lat=20.7071):
    h=np.radians(280.46061837+360.98564736629*(mjd+2400000.5-2451545.)+lon-ra); d=np.radians(de); f=np.radians(lat); return np.arctan2(np.sin(h),np.tan(f)*np.cos(d)-np.sin(d)*np.cos(h))
class Gotov:
    """podgotovlennaya yacheika: dlya kazhdogo kadra fizicheskoe predskazanie i normirovka (float16 na videokarte)"""
    def __init__(s,nm,dt=.02,vlozh=None,kad=None,rr=2,tiho=True):
        t0=time.time(); ku=FZ.Kub(nm,vlozh,kad); ku.stopki(); ku.kalib(); ku.stopki(); s.ku=ku; s.N,s.H,s.W=ku.N,ku.H,ku.W; pg=FZ.Podgonka(ku,rr=rr); h=torch.float16
        s.u=torch.zeros(s.N,s.H,s.W,dtype=h,device=dev); s.M=s.u.clone(); s.T=s.u.clone(); s.s=s.u.clone(); s.ok=torch.zeros(s.N,s.H,s.W,dtype=torch.bool,device=dev); s.vf=s.u.clone(); s.D=s.u.clone(); s.g=torch.zeros(s.N,device=dev); me=[]
        y0=ku.m['y']; r0,d0=y0.get('ra',None),y0.get('de',None)
        if r0 is None:
            cr,cp=ku.kad[0]['crval'],ku.kad[0]['crpix']; n=ku.kad[0]['n']; xi=-((n[1]/2)-cp[0])*.25/3600*np.pi/180; et=((n[0]/2)-cp[1])*.25/3600*np.pi/180; D0=np.radians(cr[1]); rho=max(np.hypot(xi,et),1e-12); cc=np.arctan(rho); d0=float(np.degrees(np.arcsin(np.cos(cc)*np.sin(D0)+et*np.sin(cc)*np.cos(D0)/rho))); r0=float(cr[0]+np.degrees(np.arctan2(xi*np.sin(cc),rho*np.cos(D0)*np.cos(cc)-et*np.sin(D0)*np.sin(cc))))
        s.rade=(r0,d0); s.p=torch.zeros(s.N,52,device=dev)
        for i in range(s.N):
            d=pg.obe(i,dt); k=ku.kad[i]; Mp=d['M'].clamp(min=0); fz=d['g']**2+d['vM'].clamp(min=0)+Mp*(k['k']/max(k['gain'],.3))*ku.c[i]; S=torch.sqrt(fz+(.02*Mp)**2); g=d['g'].median(); s.g[i]=g
            s.u[i]=torch.where(d['ok'],(d['y']-d['M'])/S,0.).clamp(-3e4,3e4).to(h); s.M[i]=(d['M']/g).clamp(-3e4,6e4).to(h); s.T[i]=(d['T']/g).clamp(-3e4,6e4).to(h); s.s[i]=(S/g).clamp(max=6e4).to(h); s.vf[i]=(torch.sqrt(fz)/S).to(h); s.ok[i]=d['ok']&torch.isfinite(S); s.D[i]=(d['D']/S).clamp(-100,100).to(h); q=paral(k['mjd'],r0,d0); z=np.radians(90-max(k.get('alt',45),20)); pa=np.radians(k.get('pa',0.)); s.p[i]=pg.p if getattr(pg,'p',None) is not None else 0.
            me.append([*(1. if BN[c]==k['f'] else 0. for c in range(5)),(k['see']-1.2)*2,float(torch.log(g)),(k.get('am',1.2)-1.3)*3,np.sin(q)*np.tan(z),np.cos(q)*np.tan(z),np.sin(pa),np.cos(pa),np.sin(4*pa),np.cos(4*pa),np.log(k['exp']/40.),float(ku.c[i]-1)*10])
        s.me=torch.tensor(np.array(me),dtype=torch.float32,device=dev); s.tt=ku.t; s.b=ku.b; sr=torch.stack([1/torch.sqrt(ku.S0[c].median().clamp(min=1e-12)) for c in range(5)]); s.st=torch.asinh(ku.med/sr[:,None,None]).div(3).to(h); s.my=ku.myag; s.va=None; ku.q=ku.bad=ku.C=None; s.t=time.time()-t0
        if not tiho: print('gotova',nm.split('/')[-1],s.N,round(s.t,1),'s',flush=True)
class LN(nn.Module):
    def __init__(s,c): super().__init__(); s.g=nn.Parameter(torch.ones(c)); s.b=nn.Parameter(torch.zeros(c))
    def forward(s,x): v=x.float(); v=v*torch.rsqrt(v.pow(2).mean(1,keepdim=True)+1e-5); return v.to(x.dtype)*s.g[:,None,None]+s.b[:,None,None]
class Blok(nn.Module):
    def __init__(s,c,m,k=5): super().__init__(); s.d=nn.Conv2d(c,c,k,padding=k//2,groups=c); s.n=LN(c); s.a=nn.Conv2d(c,3*c,1); s.o=nn.Conv2d(3*c,c,1); s.f=nn.Linear(m,2*c); nn.init.zeros_(s.f.weight); nn.init.zeros_(s.f.bias); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,x,m): a,b=s.f(m).chunk(2,1); h=s.n(s.d(x)); h=h*(1+a[:,:,None,None])+b[:,:,None,None]; return x+s.o(F.gelu(s.a(h)))
class Set(nn.Module):
    """U-obraznaya set': popravka k fizicheskomu predskazaniyu i razbros modeli"""
    def __init__(s,c=(40,72,128),n=(3,3,4),nin=13,nm=16,d=64):
        super().__init__(); s.cfg=dict(c=c,n=n,nin=nin,nm=nm,d=d); s.mk=nn.Linear(52,16); s.mm=nn.Sequential(nn.Linear(nm+16,d),nn.GELU(),nn.Linear(d,d),nn.GELU()); s.i=nn.Conv2d(nin,c[0],3,padding=1)
        s.e1=nn.ModuleList(Blok(c[0],d) for _ in range(n[0])); s.d1=nn.Conv2d(c[0],c[1],2,2); s.e2=nn.ModuleList(Blok(c[1],d) for _ in range(n[1])); s.d2=nn.Conv2d(c[1],c[2],2,2); s.e3=nn.ModuleList(Blok(c[2],d,7) for _ in range(n[2])); s.u2=nn.Conv2d(c[2],4*c[1],1); s.g2=nn.ModuleList(Blok(c[1],d) for _ in range(n[1])); s.u1=nn.Conv2d(c[1],4*c[0],1); s.g1=nn.ModuleList(Blok(c[0],d) for _ in range(n[0])); s.o=nn.Conv2d(c[0],2,3,padding=1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias); s.o.bias.data[1]=-2.
    def forward(s,x,me,p):
        m=s.mm(torch.cat([me,s.mk(p)],1)); a=s.i(x)
        for b in s.e1: a=b(a,m)
        c=s.d1(a)
        for b in s.e2: c=b(c,m)
        d=s.d2(c)
        for b in s.e3: d=b(d,m)
        c=c+F.pixel_shuffle(s.u2(d),2)
        for b in s.g2: c=b(c,m)
        a=a+F.pixel_shuffle(s.u1(c),2)
        for b in s.g1: a=b(a,m)
        o=s.o(a).float(); return o[:,0],F.softplus(o[:,1])
def vhod(G,i,z):
    """vhodnye karty dlya kadrov i, kuski z=(y0,x0,h)"""
    L=[]
    for a,(y0,x0,hh,ww) in zip(i,z):
        c=slice(y0,y0+hh),slice(x0,x0+ww); M=G.M[a][c].float(); T=G.T[a][c].float(); S=G.s[a][c].float(); st=G.st[(slice(None),*c)].float().clone(); st[int(G.b[a])]=torch.asinh(T)/3; L.append(torch.cat([torch.stack([torch.asinh(M)/3,torch.asinh(T)/3,((T-M)/S).clamp(-10,10)/3,G.D[a][c].float().clamp(-10,10)/3,G.vf[a][c].float(),torch.log(S.clamp(min=1e-3)).clamp(-3,9)/3,(G.my[a][c].float()/15),G.ok[a][c].float()]),st]))
    return torch.stack(L)
PSH=lambda p: torch.clamp(p*3,-6,6)
def shag(net,G,i,z,nu=4.,sf=None):
    x=vhod(G,i,z); c=[(slice(a,a+h),slice(b,b+w)) for a,b,h,w in z]; u=torch.stack([G.u[a][q].float() for a,q in zip(i,c)]); ok=torch.stack([G.ok[a][q] for a,q in zip(i,c)]); vf=torch.stack([G.vf[a][q].float() for a,q in zip(i,c)]); ii=torch.as_tensor(i,device=dev)
    with torch.autocast('cuda',dtype=torch.bfloat16): mu,sg=net(x,G.me[ii],PSH(G.p[ii]))
    v=vf**2+(sg**2 if sf is None else sf**2); r2=(u-mu)**2/v; l=.5*torch.log(v)+(nu+1)/2*torch.log1p(r2/nu); zv=(F.max_pool2d(x[:,1:2],3,1,1)[:,0]>.6).float(); w=ok.float(); w1=w*zv; w0=w*(1-zv); return .5*(l*w0).sum()/w0.sum().clamp(min=1)+.5*(l*w1).sum()/w1.sum().clamp(min=1),mu,v
def uchit(fajly,vyh,min_=20,B=48,h=96,pul=3,nach=None,lr=2e-3,cfg=None,log=print,dts=(.02,.02,60.,200.),seed=0,na_yach=400,zamena=250):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); net=Set(**(cfg or {})).to(dev); 
    if nach: net.load_state_dict(torch.load(nach,map_location=dev)['w'])
    n=sum(p.numel() for p in net.parameters()); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,betas=(.9,.98)); t0=time.time(); log('vesov',n); ema={k:v.clone() for k,v in net.state_dict().items()}; por=[]; 
    def sled():
        nonlocal por
        if not por: por=list(rng.permutation(len(fajly)))
        return fajly[por.pop()]
    P=[Gotov(sled(),dt=float(rng.choice(dts))) for _ in range(min(pul,len(fajly)))]; st=0; A=[]; t1=time.time(); T=min_*60; ny=len(P)
    while time.time()-t1<T:
        d=(time.time()-t1)/T; 
        for q in opt.param_groups: q['lr']=lr*min(1,(st+1)/300)*(.5*(1+np.cos(np.pi*d))*.97+.03)
        G=P[int(rng.integers(len(P)))]; i=rng.integers(0,G.N,B).tolist(); z=[(int(rng.integers(0,G.H-h+1)),int(rng.integers(0,G.W-h+1)),h,h) for _ in i]; l,mu,v=shag(net,G,i,z,sf=.15 if d<.12 else None); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); A.append(l.detach()); st+=1
        if st%10==0:
            with torch.no_grad():
                for k,v_ in net.state_dict().items(): ema[k].lerp_(v_,.02) if v_.is_floating_point() else ema[k].copy_(v_)
        if st%zamena==0:
            log(time.strftime('%H:%M:%S',time.gmtime()),'shag',st,'poterya',round(float(torch.stack(A).mean()),4),'dolya vremeni',round(d,2),'yacheek',ny); A=[]
            if len(fajly)>len(P): P.pop(0); P.append(Gotov(sled(),dt=float(rng.choice(dts)))); ny+=1
    torch.save(dict(w=ema,cfg=net.cfg,st=st,ny=ny,min_=min_),vyh); log('sohranena',vyh,st,round(time.time()-t0)); return net
def vzyat(f): d=torch.load(f,map_location=dev,weights_only=False); n=Set(**d['cfg']).to(dev); n.load_state_dict(d['w']); n.eval(); return n
@torch.no_grad()
def ostatok(net,G,i,kus=800,kr=32):
    """popravka seti dlya celogo kadra: ostatok v edinicah s i polnyj razbros"""
    H,W=G.H,G.W; mu=torch.zeros(H,W,device=dev); v=torch.ones(H,W,device=dev); ys=list(range(0,H,kus-2*kr)); xs=list(range(0,W,kus-2*kr)); ii=torch.tensor([i],device=dev)
    for a in ys:
        for b in xs:
            y0=min(a,max(0,H-kus)); x0=min(b,max(0,W-kus)); hh=min(kus,H)//4*4; ww=min(kus,W)//4*4; y0=min(y0,H-hh); x0=min(x0,W-ww); x=vhod(G,[i],[(y0,x0,hh,ww)])
            with torch.autocast('cuda',dtype=torch.bfloat16): m,sg=net(x,G.me[ii],PSH(G.p[ii]))
            ya=0 if y0==0 else kr; xa=0 if x0==0 else kr; c=slice(y0+ya,y0+hh),slice(x0+xa,x0+ww); mu[c]=m[0][ya:,xa:]; v[c]=(sg[0]**2)[ya:,xa:]
    return G.u[i].float()-mu,G.vf[i].float()**2,v
if __name__=='__main__':
    c=json.load(open(sys.argv[1])); F_=c['fajly'] if isinstance(c['fajly'],list) else sorted(glob.glob(c['fajly'])); lg=open(c['vyh']+'.log','a')
    def log(*a): print(*a,flush=True); print(*a,file=lg,flush=True)
    uchit(F_,c['vyh'],**c.get('a',{}),log=log)
