# N313: set', kotoraya na pare snimkov s pochti odinakovym Solncem ishchet NOVOE na vtorom
import os,sys,time,json,math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from stupen2 import gau
class Bl(nn.Module):
    def __init__(s,a,b): super().__init__(); s.a=nn.Conv2d(a,b,3,padding=1); s.b=nn.Conv2d(b,b,3,padding=1); s.n1=nn.GroupNorm(8,b); s.n2=nn.GroupNorm(8,b); s.r=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
    def forward(s,x): y=F.silu(s.n1(s.a(x))); return F.silu(s.n2(s.b(y))+s.r(x))
class Set(nn.Module):
    def __init__(s,c=(32,64,96,128),vh=6):
        super().__init__(); s.e=nn.ModuleList([Bl(vh if i==0 else c[i-1],c[i]) for i in range(len(c))]); s.d=nn.ModuleList([Bl(c[i]+c[i+1],c[i]) for i in range(len(c)-1)]); s.o=nn.Conv2d(c[0],1,1); nn.init.constant_(s.o.bias,-5.)
    def forward(s,x):
        L=[]
        for i,b in enumerate(s.e):
            x=b(x); L.append(x)
            if i<len(s.e)-1: x=F.avg_pool2d(x,2)
        for i in reversed(range(len(s.d))): x=s.d[i](torch.cat([L[i],F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)],1))
        return s.o(x)[:,0]
def vhod(A,B,shA,shB):
    """A,B (n,H,W) otnositel'naya yarkost'; sh shum"""
    a,b=torch.asinh(A*2)/1.5,torch.asinh(B*2)/1.5; return torch.stack([a,b,(b-a)*2,gau(b-a,1.5)*3,torch.log10(shA.clamp(1e-3,1))+1.5,torch.log10(shB.clamp(1e-3,1))+1.5],1)
def shum(G): return .62*torch.sqrt((G/30+3.7).clamp(min=3.7))/G.clamp(min=2.)
def pyatno(H,rn,dev,vid):
    """maska i velichina izmeneniya v okne H: vid 0 pyatno, 1 liniya, 2 tochka"""
    yy,xx=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(H,device=dev).float(),indexing='ij'); y,x=rn.uniform(12,H-12,2)
    if vid==0:
        r=float(np.exp(rn.uniform(np.log(2.),np.log(18.)))); th=torch.atan2(yy-y,xx-x); d=torch.sqrt((yy-y)**2+(xx-x)**2); kr=torch.ones_like(d)
        for m in range(2,6): kr=kr+rn.uniform(0,.35)*torch.cos(m*th+rn.uniform(0,6.28))
        d=d/(r*kr.clamp(min=.3)); p=.5*torch.exp(-d**2/2)+.5*torch.sigmoid((1-d)*rn.uniform(2,8)); am=np.exp(rn.uniform(np.log(.08),np.log(.6)))*rn.choice([-1,1])
        if rn.random()<.3: p=p-rn.uniform(.5,2)*torch.exp(-(d*r/max(1.,r*.25))**2/2)
        return am*p,(d<1.2),(y,x,r,am)
    if vid==1:
        L=rn.uniform(10,70); a=rn.uniform(0,3.14); w=rn.uniform(.6,1.6); u=(xx-x)*math.cos(a)+(yy-y)*math.sin(a); v=-(xx-x)*math.sin(a)+(yy-y)*math.cos(a)+rn.uniform(-.006,.006)*u**2; am=np.exp(rn.uniform(np.log(.12),np.log(.7)))*rn.choice([-1,1]); p=torch.exp(-(v/w)**2/2)*torch.sigmoid((L/2-u.abs())); 
        if rn.random()<.35: s=rn.uniform(3,7); p=p+torch.exp(-((v-s)/w)**2/2)*torch.sigmoid((L/2-u.abs()))
        return am*p,(p>.3),(y,x,L,am)
    w=rn.uniform(.6,1.5); am=np.exp(rn.uniform(np.log(.4),np.log(4.))); p=torch.exp(-((yy-y)**2+(xx-x)**2)/2/w**2); q=am*p
    if rn.random()<.5: a=rn.uniform(0,6.28); s=rn.uniform(2,4); q=q-min(.9,am)*torch.exp(-((yy-y-s*math.sin(a))**2+(xx-x-s*math.cos(a))**2)/2/w**2)
    return q,(p>.2),(y,x,w,am)
from stupen2 import varp

def okno(k,KLE,j,y,x,H):
    g,R0,V0,G0=KLE[k]; a=R0[j,y:y+H,x:x+H]; v=V0[j,y:y+H,x:x+H]; G=G0[j,y//16:(y+H+15)//16,x//16:(x+H+15)//16]; return a,v,G
def partiya(KLE,KS,PA,STR,idk,rn,n=32,H=128,dev=('cuda' if torch.cuda.is_available() else 'cpu'),cisto=False,doli=.6):
    """-> vhod, metka, ves; chast' vtoryh kadrov s podsazhennym novym"""
    A=[];B=[];VA=[];GA=[];GB=[];Y=torch.zeros(n,H,H,device=dev); inf=[]; hv=[]
    while len(A)<n:
        a=int(idk[rn.integers(len(idk))]); x,y=PA[a]; P=x if (len(x) and (rn.random()<doli or not len(y))) else y
        if not len(P): continue
        j,k=P[rn.integers(len(P))]; 
        if rn.random()<.5: j,k=k,j
        y0,x0=(rn.integers(0,(512-H)//16+1,2)*16).tolist(); q=okno(KS[a],KLE,j,y0,x0,H); r=okno(KS[a],KLE,k,y0,x0,H); v=q[1]&r[1]
        if v.float().mean()<.7: continue
        A.append(q[0]);B.append(r[0]);VA.append(v);GA.append(q[2]);GB.append(r[2]);hv.append((a,j,k,y0,x0))
    A=torch.stack(A).to(dev).float();B=torch.stack(B).to(dev).float();V=torch.stack(VA).to(dev).float(); up=lambda G:F.interpolate(torch.stack(G).to(dev).float()[:,None],size=(H,H),mode='nearest')[:,0].clamp(min=2.); shA=shum(up(GA)); shB=shum(up(GB))
    if not cisto:
        am_=torch.tensor(rn.choice([0.,.5,1.,2.],n,p=[.3,.3,.25,.15]),device=dev).float(); P_=F.interpolate(torch.randn(n,2,5,5,device=dev),size=(H,H),mode='bicubic',align_corners=False).permute(0,2,3,1)*am_[:,None,None,None]; B=varp(B,P_); V=V*(varp(V,P_,'bilinear')>.99).float()
        for i in range(n):
            u=rn.random()
            if u<.2: A[i]=gau(A[i][None],float(rn.uniform(.3,.9)))[0]
            elif u<.4: B[i]=gau(B[i][None],float(rn.uniform(.3,.9)))[0]
    if not cisto:
        for i in range(n):
            if rn.random()<.25: continue
            for _ in range(int(rn.integers(1,4))):
                u=rn.random()
                if u<.45 and len(STR[hv[i][0]])>3:
                    a,j,k,y0,x0=hv[i]; sy,sx=STR[a][rn.integers(len(STR[a]))]; r=float(rn.uniform(3,11)); w=int(2.2*r)+2; sy,sx=int(sy),int(sx)
                    if sy-w<0 or sx-w<0 or sy+w+1>512 or sx+w+1>512: continue
                    if not KLE[KS[a]][2][k,sy-w:sy+w+1,sx-w:sx+w+1].all(): continue
                    S=KLE[KS[a]][1][k,sy-w:sy+w+1,sx-w:sx+w+1].to(dev).float(); y,x=rn.integers(w,H-w,2).tolist(); D=B[i,y-w:y+w+1,x-w:x+w+1]; hp=lambda z:z-gau(z[None],r*.9)[0]; yy,xx=torch.meshgrid(torch.arange(-w,w+1,device=dev).float(),torch.arange(-w,w+1,device=dev).float(),indexing='ij'); m=torch.sigmoid((r-torch.sqrt(yy**2+xx**2))*1.5); hs=hp(S); hd=hp(D); d=m*(hs-hd)
                    if float((d.abs()*(m>.5)).max())<.12: continue
                    B[i,y-w:y+w+1,x-w:x+w+1]=D+d; Y[i,y-w:y+w+1,x-w:x+w+1]=torch.maximum(Y[i,y-w:y+w+1,x-w:x+w+1],(m>.5).float()); inf.append((i,y,x,r,3,float(d.abs().max())))
                else:
                    vid=0 if u<.78 else (1 if u<.92 else 2); p,m,z=pyatno(H,rn,dev,vid); B[i]=(1+B[i])*(1+p)-1; Y[i]=torch.maximum(Y[i],m.float()); inf.append((i,z[0],z[1],z[2],vid,z[3]))
    # malen'kie sdvigi i povoroty
    A=(A+0)*V; B=(B+shB*0)*V; k=int(rn.integers(4)); f=rn.random()<.5; T=lambda z:(torch.flip(torch.rot90(z,k,(1,2)),(2,)) if f else torch.rot90(z,k,(1,2)))
    if not cisto: A,B,V,Y,shA,shB=[T(z) for z in (A,B,V,Y,shA,shB)]
    return vhod(A,B,shA,shB),Y*V,V,inf,hv
def uchit(KLE,KS,PA,STR,idk,shag=3000,n=32,H=128,lr=2e-3,dev=('cuda' if torch.cuda.is_available() else 'cpu'),net=None,log=None,sek=1e9,seed=0,vid_=200):
    rn=np.random.default_rng(seed); net=net or Set().to(dev); o=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); t0=time.time(); L=0.
    for s in range(shag):
        lr_=lr*min(1,(s+1)/200)*(.5+.5*math.cos(math.pi*s/shag))+1e-5
        for g in o.param_groups: g['lr']=lr_
        X,Y,V,inf,hv=partiya(KLE,KS,PA,STR,idk,rn,n,H,dev)
        with torch.autocast('cuda',dtype=torch.bfloat16): z=net(X)
        z=z.float(); p=torch.sigmoid(z); b=F.binary_cross_entropy_with_logits(z,Y,reduction='none'); w=torch.where(Y>.5,(1-p)**1.5*4,p**1.5); l=((b*w*V).sum((1,2))/(1+Y.sum((1,2))*2+.002*H*H)).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); o.step(); L=.98*L+.02*float(l) if s else float(l)
        if s%vid_==0 and log is not None: log(f"{time.strftime('%H:%M:%S')} shag {s} poteri {L:.4f} sek {time.time()-t0:.0f}")
        if time.time()-t0>sek: break
    return net

def karty(net,R0,V0,G0,P,H=512,dev=('cuda' if torch.cuda.is_available() else 'cpu'),pak=6):
    """P spisok (j,k); -> logity novogo na k po sravneniyu s j, (n,512,512) (nan gde net dannyh)"""
    O=[]
    for a in range(0,len(P),pak):
        p=np.array(P[a:a+pak]); A=R0[p[:,0]].to(dev).float(); B=R0[p[:,1]].to(dev).float(); V=(V0[p[:,0]]&V0[p[:,1]]).to(dev); up=lambda G:F.interpolate(G.to(dev).float()[:,None],size=(H,H),mode='nearest')[:,0].clamp(min=2.); sa=shum(up(G0[p[:,0]])); sb=shum(up(G0[p[:,1]]))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): z=net(vhod(A*V,B*V,sa,sb))
        z=z.float(); w=-F.max_pool2d(-V.float()[:,None],9,1,4)[:,0]>0; z[~w]=float('nan'); O.append(z)
    return torch.cat(O)

from stupen2 import varp,vys,kadry,gruppy_prol
def _pol(X): S=gau(X,1.2)-gau(X,6.); return S
def _ncc(FA,FB,n,md):
    """pik korrelyacii: X(d)=sum A(p) B(p+d) -> sdvig d, chtoby B(p+d)=A(p)"""
    X=torch.fft.irfft2(FA.conj()*FB,s=(n,n)); iy=torch.cat([torch.arange(0,md+1),torch.arange(n-md,n)]).to(X.device); X=torch.roll(X[...,iy,:][...,iy],(md,md),(-2,-1)); W=2*md+1; m=X.flatten(-2); k=m.argmax(-1); y,x=torch.div(k,W,rounding_mode='floor'),k%W; pk=m.gather(-1,k[...,None])[...,0]; me=m.median(-1).values; mad=1.48*(m-me[...,None]).abs().median(-1).values; yc,xc=y.clamp(1,W-2),x.clamp(1,W-2); f=lambda a,b:m.gather(-1,((yc+a)*W+xc+b)[...,None])[...,0]; c=f(0,0); l,u=f(-1,0),f(1,0); dy=(.5*(l-u)/(l-2*c+u-1e-6)).clamp(-1,1); l,u=f(0,-1),f(0,1); dx=(.5*(l-u)/(l-2*c+u-1e-6)).clamp(-1,1); return torch.stack([yc-md+dy,xc-md+dx],-1),(pk-me)/(mad+1e-6)
def sovm_par(A,B,VA,VB,md=60,blk=160,sh=88):
    """sovmestit' B s A (n,512,512): obshchij sdvig, potom pole 5x5 kuskov -> B', V', z obshchij, razbros polya"""
    n,H,W=A.shape; nr=lambda S,V:(S*V/torch.sqrt(((S*V)**2).sum((-2,-1),keepdim=True)/V.sum((-2,-1),keepdim=True).clamp(min=1)+1e-9)).clamp(-4,4)
    SA=nr(_pol(A*VA),VA.float()); SB=nr(_pol(B*VB),VB.float()); d,z=_ncc(torch.fft.rfft2(SA,s=(1024,1024)),torch.fft.rfft2(SB,s=(1024,1024)),1024,md); P=d[:,None,None,:].expand(n,H,W,2).clone(); y0=torch.arange((H-blk)%sh//2,H-blk+1,sh,device=A.device); ny=len(y0); hann=torch.hann_window(blk,device=A.device)[:,None]*torch.hann_window(blk,device=A.device)[None]
    for it,mm in enumerate((10,4)):
        Bw=varp(B*VB,P); Vw=varp(VB.float(),P,'bilinear')>.99; Sb=nr(_pol(Bw*Vw),Vw.float()); un=lambda X:X.unfold(1,blk,sh).unfold(2,blk,sh); v=(VA&Vw).float(); ok=un(v).mean((-2,-1)); a=un(SA*v)*hann; b=un(Sb*v)*hann; e,q=_ncc(torch.fft.rfft2(a,s=(256,256)),torch.fft.rfft2(b,s=(256,256)),256,mm); g=(q>6)&(ok>.4); e=torch.where(g[...,None],e,torch.full_like(e,float('nan'))); f=e.reshape(n,-1,2); md_=torch.nanmedian(f,1).values; md_=torch.nan_to_num(md_); bad=~g|((e-md_[:,None,None]).abs().max(-1).values>5); e=torch.where(bad[...,None],md_[:,None,None].expand_as(e),torch.nan_to_num(e))
        E=e.permute(0,3,1,2); c=(y0+blk/2.); yy=((torch.arange(H,device=A.device)+.0)-c[0])/(c[-1]-c[0])*2-1; gy,gx=torch.meshgrid(yy,yy,indexing='ij'); F_=F.grid_sample(E,torch.stack([gx,gy],-1)[None].expand(n,-1,-1,-1),mode='bicubic' if ny>3 else 'bilinear',padding_mode='border',align_corners=True); P=P+F_.permute(0,2,3,1)
    return varp(B*VB,P),varp(VB.float(),P,'bilinear')>.99,z,P
def rezk(R,V,s):
    v=V.float(); return gau(R*v,s)/gau(v,s).clamp(min=.05)*v
def odno_prohod(net,I,V,g,M,dl=5.,ds=.4,raz=60.,maxp=8,kraj=12,por=-1.,vernut=False,C=None):
    """kletka: I (N,512,512) DN, V, tablica g (dn, sub_solar_*, md, spacecraft_altitude) -> kandidaty (oba napravleniya)"""
    R,sh,G=vys(I,V); lo=g.sub_solar_longitude.values; la=g.sub_solar_latitude.values; dn=g.dn.values; D=np.abs((lo[:,None]-lo[None]+180)%360-180); S=np.abs(la[:,None]-la[None]); dt=dn[None]-dn[:,None]; ep=gruppy_prol(dn,30.); K={}
    for j,k in np.argwhere((D<=dl)&(S<=ds)&(dt>raz)): K.setdefault((ep[j],ep[k]),[]).append((D[j,k]+4*S[j,k]+15./min(g.md[j],g.md[k]),int(j),int(k)))
    O=[]; npr=0; dbg=[]; VM=V&M[None]
    for (a,b),L in K.items():
        L=sorted(L); isp={}; PP=[]
        for c,j,k in L:
            if isp.get(j,0)>=2 or isp.get(k,0)>=2: continue
            isp[j]=isp.get(j,0)+1; isp[k]=isp.get(k,0)+1; PP.append((j,k))
            if len(PP)>=maxp: break
        p=np.array(PP); A,B,VA,VB=R[p[:,0]],R[p[:,1]],V[p[:,0]],V[p[:,1]]; ov=(VM[p[:,0]]&VM[p[:,1]]).float().mean((1,2)); f=ov>.1
        if not f.any(): continue
        p=p[f.cpu().numpy()]; A,B,VA,VB=A[f],B[f],VA[f],VB[f]; Bw,Vw,z,Pf=sovm_par(A,B,VA,VB); gz=z>9
        if not gz.any(): continue
        p=p[gz.cpu().numpy()]; A,Bw,VA,Vw,Pf=A[gz],Bw[gz],VA[gz],Vw[gz],Pf[gz]; W=VA&Vw
        if C is not None:
            CA=C[p[:,0]]; CB=varp(C[p[:,1]].float(),Pf,'bilinear')>.02; A,Bw=torch.where(CB&(A>Bw),Bw,A),torch.where(CA&(Bw>A),A,Bw)
        sa=sh[p[:,0]]; sb=varp(sh[p[:,1]],Pf,'bilinear').clamp(min=1e-3); w=-F.max_pool2d(-W.float()[:,None],2*kraj+1,1,kraj)[:,0]>0; npr+=len(p); X1=vhod(A*W,Bw*W,sa,sb); X2=vhod(Bw*W,A*W,sb,sa)
        for nap,X in ((1,X1),(-1,X2)):
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): zz=net(X)
            zz=torch.where(w&M[None],zz.float(),torch.full_like(zz.float(),float('nan')))
            # privesti k obshchim koordinatam: vse A odnoj epohi sovmestit' s pervym A
            if len(p)>1:
                u,iu=np.unique(p[:,0],return_inverse=True)
                if len(u)>1:
                    ref=R[u[0]][None].expand(len(u)-1,-1,-1); d,_=_ncc(torch.fft.rfft2(_pol(ref*V[u[0]]).clamp(-1,1),s=(1024,1024)),torch.fft.rfft2(_pol(R[u[1:]]*V[u[1:]]).clamp(-1,1),s=(1024,1024)),1024,60); d=torch.cat([torch.zeros(1,2,device=d.device),d])[iu]; Pd=d[:,None,None,:].expand(-1,A.shape[1],A.shape[2],2); vv=varp(torch.isfinite(zz).float(),Pd,'nearest')>.5; zz=torch.where(vv,varp(torch.nan_to_num(zz,nan=-9.),Pd,'bilinear'),torch.full_like(zz,float('nan'))); jr=int(u[0])
                else: jr=int(u[0])
            else: jr=int(p[0,0])
            zm=-F.max_pool2d(-F.max_pool2d(torch.nan_to_num(zz,nan=-30.)[:,None],5,1,2),1)[:,0]; v=torch.isfinite(zz); n=v.sum(0); s=torch.where(v,zm,torch.zeros_like(zm)).sum(0)/n.clamp(min=1); mn=torch.where(v,zm,torch.full_like(zm,99.)).min(0).values; t=torch.where(n>=3,s,torch.where(n==2,s-.5,s-1.5)); t[n==0]=-20; m=F.max_pool2d(t[None,None],13,1,6)[0,0]; q=torch.nonzero((t==m)&(t>por))
            for y,x in q.tolist(): O.append(dict(nap=nap,a=int(a),b=int(b),y=y,x=x,z=round(float(s[y,x]),2),t=round(float(t[y,x]),2),mn=round(float(mn[y,x]),2),n=int(n[y,x]),da=round(float(dn[ep==a].mean())),db=round(float(dn[ep==b].mean())),jr=jr,pary=[(int(i),int(j)) for i,j in p]))
    return O,npr

def ubrat_povtory(O,r=10):
    """ostavit' samyj sil'nyj v radiuse r tochek (v predelah napravleniya)"""
    O=sorted(O,key=lambda o:-o['t']); K=[]
    for o in O:
        if all(o['nap']!=k['nap'] or max(abs(o['y']-k['y']),abs(o['x']-k['x']))>r for k in K): K.append(o)
    return K

class Kub:
    """raskodirovannye kletki kuska mestnosti: sobiraet kletku s polyami"""
    def __init__(s,DIR,IN,i0,i1,j0,j1,imena=None,dev=('cuda' if torch.cuda.is_available() else 'cpu')):
        import zstandard; s.dev=dev; q=IN[IN.i.between(i0-1,i1)&IN.j.between(j0-1,j1)]; 
        if imena is not None: q=q[q.n.isin(imena)]
        s.q=q; s.k={}; z=zstandard.ZstdDecompressor()
        for n,g in q.groupby('n'):
            with open(os.path.join(DIR,n+'.kl'),'rb') as f:
                for r in g.itertuples(): f.seek(r.o); s.k[(n,r.i,r.j)]=(np.frombuffer(z.decompress(f.read(r.l),max_output_size=512*512),np.uint8).reshape(512,512),r.p9)
    def kletka(s,i,j,m=96,minmd=8.,mind=.2):
        g=s.q[(s.q.i==i)&(s.q.j==j)&(s.q.d>mind)&(s.q.md>=minmd)].sort_values('dn').reset_index(drop=True)
        if len(g)<2: return g,None,None
        H=512+2*m; O=np.zeros((len(g),H,H),np.float32); KL=np.zeros((len(g),H,H),bool)
        for a,n in enumerate(g.n):
            for di in (-1,0,1):
                for dj in (-1,0,1):
                    c=s.k.get((n,i+di,j+dj))
                    if c is None: continue
                    x0,x1=max(0,m+di*512),min(H,m+(di+1)*512); y0,y1=max(0,m+dj*512),min(H,m+(dj+1)*512); t=c[0][y0-(m+dj*512):y1-(m+dj*512),x0-(m+di*512):x1-(m+di*512)]; KL[a,y0:y1,x0:x1]=t>=254; O[a,y0:y1,x0:x1]=np.where(t>0,np.maximum((t.astype(np.float32)/250)**2*(c[1]+4)-4,-3.9)+1e4,0)
        q=torch.from_numpy(O).to(s.dev); s.C=torch.from_numpy(KL).to(s.dev); V=q>0; return g,(q-1e4)*V,V
