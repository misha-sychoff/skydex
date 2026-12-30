# N293, vtoroj etap: set', kotoraya smotrit na shest' pricelov srazu i ishchet risunok, kotoryj est' tol'ko na zvezde
import sys,os,time,json,math,threading,queue,numpy as np,torch,torch.nn as nn,torch.nn.functional as Fn
sys.path.insert(0,'/content/bl'); import shir293 as sh
D='cuda' if torch.cuda.is_available() else 'cpu'; NF=1024; NT=138
def upakovat(Xs):
    """shest' pricelov [T,N] -> uint8 [6,138,N]: otkloneniya v edinicah shuma kletki (2 otscheta), shag 0.25, nol' = 40"""
    O=[]
    for X in Xs:
        E,m,G,S=sh.forma(X.mean(0)); T=X.shape[0]//2*2; Y=X[:T].reshape(T//2,2,-1).mean(1); Y=Y/(np.repeat(G,NF)*np.tile(S,len(G))).astype(np.float32)-1; Y[:,~m]=0
        Y=Y[:NT] if len(Y)>=NT else np.pad(Y,((0,NT-len(Y)),(0,0)),mode='reflect'); O.append(np.clip(np.round(Y/.009*4)+40,0,255).astype(np.uint8))
    return np.stack(O)
# ---------- risovanie signalov: moshchnost' [B,3 pricela,T,F] v dolyah, normirovannaya na edinicu
def signaly(B,g,F=NF,T=NT):
    u=lambda a,b,s=(B,): a+(b-a)*torch.rand(s,device=D,generator=g); t=torch.arange(T,device=D).float()*2.116; f=torch.arange(F,device=D).float(); P=torch.zeros(B,3,T,F,device=D); vid=torch.randint(0,8,(B,),device=D,generator=g)
    f0=u(40,F-40); w=torch.exp(u(0,math.log(260))); tt=t[None,None]+torch.arange(3,device=D)[None,:,None]*640.+u(0,3000)[:,None,None]   # vremya idyot cherez vse pricely
    prof=lambda c,w: torch.sigmoid((w[...,None]/2-(f-c[...,None]).abs())/(.06*w[...,None]+.35))   # ploskaya polosa s kraem
    base=prof(f0,w)[:,None,None]*torch.ones(B,3,T,1,device=D)
    per=torch.exp(u(math.log(5),math.log(200)))[:,None,None]; faz=(tt/per)%1; duty=u(.12,.6)[:,None,None]; key=(faz<duty).float()
    bits=((torch.sin(torch.floor(tt/per*4)*12.9898+f0[:,None,None])*43758.5453)%1>.5).float()
    dr=torch.exp(u(math.log(.02),math.log(4)))*torch.where(u(0,1)<.5,1.,-1.); 
    for k in range(8):
        i=torch.where(vid==k)[0]
        if not len(i): continue
        a=base[i]; ti=tt[i]
        if k==1: a=a*key[i][...,None]
        elif k==2: a=a*bits[i][...,None]
        elif k==3:   # svist: pryamoj drejf s zavorotom v okne
            c=(f0[i][:,None,None]+dr[i][:,None,None]*(ti-ti[:,:1,:1]))%F; a=prof(c,(w[i].clamp(max=24))[:,None,None].expand_as(c))
        elif k==4:   # kolebanie chastoty
            c=f0[i][:,None,None]+(w[i].clamp(min=8)*1.5)[:,None,None]*torch.sin(2*math.pi*ti/per[i]); a=prof(c,(w[i].clamp(max=20))[:,None,None].expand_as(c))
        elif k==5:   # pryzhki po chastotam
            n=torch.floor((torch.sin(torch.floor(ti/per[i]*3)*78.233+f0[i][:,None,None])*43758.5453)%1*8); st=(w[i].clamp(max=16)*2.2)[:,None,None]; a=prof(f0[i][:,None,None]+(n-3.5)*st,(w[i].clamp(max=16))[:,None,None].expand_as(n))
        elif k==6:   # reshyotka linij
            st=(torch.exp(u(math.log(6),math.log(60),(len(i),))))[:,None]; q=((f[None]-f0[i][:,None])%st); q=torch.minimum(q,st-q); a=(q<.8).float()[:,None,None]*prof(f0[i],(w[i]*3).clamp(min=60))[:,None,None]*torch.ones(1,3,T,1,device=D)
        elif k==7:   # shumovaya polosa s neseushchej i sluchajnoj teksturoj
            r=torch.rand(len(i),3,T//3+1,F//8+1,device=D,generator=g)**2; r=Fn.interpolate(r,size=(T,F),mode='nearest'); a=a*r+2*prof(f0[i],torch.ones(len(i),device=D))[:,None,None]
        P[i]=a
    return P,vid
def paket(Z,rng,g,B,masht=8,polozh=.45):
    """Z: spisok uint8 [6,138,N]; vydaet z [B,6,138,1024] i metku [B,128] (1 est', 0 net, -1 ne uchityvat')"""
    A=[]; sm=[]
    for _ in range(B):
        q=Z[rng.integers(len(Z))]; N=q.shape[2]
        if rng.random()<.6: a=int(rng.integers(0,N-NF)); A.append(q[:,:,a:a+NF]); sm.append(1)
        else: a=int(rng.integers(0,(N-NF*masht)//64))*64; A.append(q[:,:,a:a+NF*masht]); sm.append(masht)
    x=torch.empty(B,6,NT,NF,device=D)
    for i,(a,m) in enumerate(zip(A,sm)):
        y=(torch.from_numpy(np.ascontiguousarray(a)).to(D).float()-40)/4; x[i]=y if m==1 else y.reshape(6,NT,NF,m).mean(3)*math.sqrt(m)
    if rng.random()<.5: x=x.flip(3)
    P,vid=signaly(B,g); en=torch.sqrt((P**2).sum((2,3)).mean(1)).clamp(min=1); sn=torch.exp(math.log(5)+(math.log(90)-math.log(5))*torch.rand(B,device=D,generator=g)); amp=(sn/en)[:,None,None,None]
    kind=torch.rand(B,device=D,generator=g); W=torch.zeros(B,6,device=D); met=torch.zeros(B,device=D); on=[0,2,4]; of=[1,3,5]; roles=torch.rand(B,6,device=D,generator=g)
    for b in range(B):
        k=float(kind[b])
        if k<polozh: W[b,on]=1; met[b]=1
        elif k<polozh+.08: W[b,:]=1
        elif k<polozh+.16: W[b,of]=1
        elif k<polozh+.24: W[b,on[int(roles[b,0]*3)]]=1
        elif k<polozh+.32: W[b,on]=1; W[b,of[int(roles[b,0]*3)]]=1
    S=torch.stack([P[:,0],P[:,0],P[:,1],P[:,1],P[:,2],P[:,2]],1); x=x+amp*S*W[:,:,None,None]
    fr=(P.amax((1,2))>.3).float(); y=Fn.max_pool1d(fr[:,None],8)[:,0]; sh_=Fn.max_pool1d(fr[:,None],25,8,12)[:,0]; y=torch.where(met[:,None]>0,torch.where(y>0,1.,torch.where(sh_>0,-1.,0.)),torch.zeros_like(y)); return x,y,vid,sn,met
def vhod(x):
    """vychitaem nepodvizhnuyu ryab': tretij snizu iz shesti srednih; dva vhoda: kartinka i srednee za pricel"""
    m=x.mean(2); r=m.sort(1).values[:,2:3]; d=x-r[:,:,None]; return torch.asinh(d/2),torch.asinh((m-r)*math.sqrt(NT)/2)
class Bl(nn.Module):
    def __init__(s,c,d=1): super().__init__(); s.a=nn.Conv2d(c,c,3,padding=(1,d),dilation=(1,d),bias=False); s.b=nn.BatchNorm2d(c); s.c=nn.Conv2d(c,c,3,padding=1,bias=False); s.d=nn.BatchNorm2d(c); s.e=nn.SiLU(inplace=True)
    def forward(s,x): return s.e(x+s.d(s.c(s.e(s.b(s.a(x))))))
class B1(nn.Module):
    def __init__(s,c,k=5): super().__init__(); s.a=nn.Conv1d(c,c,k,padding=k//2,bias=False); s.b=nn.BatchNorm1d(c); s.c=nn.Conv1d(c,c,k,padding=k//2,bias=False); s.d=nn.BatchNorm1d(c); s.e=nn.SiLU(inplace=True)
    def forward(s,x): return s.e(x+s.d(s.c(s.e(s.b(s.a(x))))))
class Set(nn.Module):
    def __init__(s,k=1.):
        super().__init__(); c=[int(q*k) for q in (24,48,96,128)]; v=lambda a,b,st: nn.Sequential(nn.Conv2d(a,b,3,st,1,bias=False),nn.BatchNorm2d(b),nn.SiLU(inplace=True))
        s.k2=nn.Sequential(nn.Conv2d(1,c[0],(5,9),(2,4),(2,4),bias=False),nn.BatchNorm2d(c[0]),nn.SiLU(inplace=True),Bl(c[0]),v(c[0],c[1],(2,2)),Bl(c[1]),Bl(c[1],2),v(c[1],c[2],(2,1)),Bl(c[2]),Bl(c[2],3),v(c[2],c[3],(2,1)),Bl(c[3]),Bl(c[3],2))
        s.k1=nn.Sequential(nn.Conv1d(1,32,9,2,4,bias=False),nn.BatchNorm1d(32),nn.SiLU(inplace=True),B1(32),nn.Conv1d(32,64,5,4,2,bias=False),nn.BatchNorm1d(64),nn.SiLU(inplace=True),B1(64),B1(64))
        s.sv=nn.Sequential(nn.Conv1d(3*c[3]+64,160,1,bias=False),nn.BatchNorm1d(160),nn.SiLU(inplace=True)); s.g=nn.Sequential(nn.Conv1d(160*7,256,1,bias=False),nn.BatchNorm1d(256),nn.SiLU(inplace=True),B1(256),B1(256),B1(256),nn.Conv1d(256,1,1))
    def forward(s,x):
        a,b=vhod(x); B=len(x); h=s.k2(a.reshape(B*6,1,NT,NF)); h=torch.cat([h.mean(2),h.amax(2),h.std(2)],1); q=s.k1(b.reshape(B*6,1,NF)); F=s.sv(torch.cat([h,q],1)); F=F.reshape(B,6,160,-1); on,of=F[:,[0,2,4]],F[:,[1,3,5]]
        return s.g(torch.cat([on.mean(1),on.amin(1),on.amax(1),of.mean(1),of.amin(1),of.amax(1),on.mean(1)-of.mean(1)],1))[:,0]
def uchit(Z,fn,sek,B=16,lr=1.2e-3,seed=0,zag=None,pech=200):
    rng=np.random.default_rng(seed); g=torch.Generator(D).manual_seed(seed); n=Set().to(D); 
    if zag: n.load_state_dict(torch.load(zag,map_location=D)['m'])
    print('vesov',sum(p.numel() for p in n.parameters()),flush=True); o=torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=1e-2); t0=time.time(); k=0; L=[]; am=D=='cuda'
    while True:
        r=(time.time()-t0)/sek
        if r>=1: break
        for q in o.param_groups: q['lr']=lr*min(1,k/300+.02)*(.5+.5*math.cos(math.pi*r))
        with torch.no_grad(): x,y,vid,sn,met=paket(Z(),rng,g,B)
        with torch.autocast('cuda',torch.bfloat16,enabled=am): p=n(x)
        p=p.float(); m=y>=0; l=Fn.binary_cross_entropy_with_logits(p[m],y[m],pos_weight=torch.tensor(2.,device=D)); o.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(n.parameters(),1.); o.step(); k+=1; L.append(float(l))
        if k%pech==0: print(time.strftime('%H:%M:%S'),k,'poterya %.4f'%np.mean(L[-pech:]),'shag/s %.1f'%(k/(time.time()-t0)),'%.0f%%'%(100*r),flush=True)
        if k%2000==0: torch.save(dict(m=n.state_dict(),k=k),fn)
    torch.save(dict(m=n.state_dict(),k=k),fn); return n
@torch.no_grad()
def sudit(n,Zq,masht=(1,8),B=12,menyat=False):
    """ochki po vsej polose: spisok (mashtab, ochki[okna,128]); menyat: roli zvezdy i mimo perestavleny"""
    n.eval(); N=Zq.shape[2]; O={}; ord_=[1,0,3,2,5,4] if menyat else [0,1,2,3,4,5]; X=torch.from_numpy(Zq[ord_])
    for m in masht:
        sg=NF*m; st=sg*7//8; a=np.r_[np.arange(0,N-sg,st),N-sg]; P=[]
        for i in range(0,len(a),B):
            x=torch.stack([X[:,:,k:k+sg] for k in a[i:i+B]]).to(D,non_blocking=True).float(); x=(x-40)/4
            if m>1: x=x.reshape(len(x),6,NT,NF,m).mean(4)*math.sqrt(m)
            with torch.autocast('cuda',torch.bfloat16,enabled=D=='cuda'): P.append(n(x).float().cpu())
        O[m]=(a,torch.cat(P).numpy())
    return O
