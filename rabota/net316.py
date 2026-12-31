# N316: set', kotoraya na pare snimkov HiRISE ishchet novoe i propavshee
import os,sys,time,json,math,glob,numpy as np,pandas as pd,torch,torch.nn.functional as F
sys.path.insert(0,'/content/luna/s313'); from set313 import Set,sovm_par,pyatno; from stupen2 import gau,varp
dev='cuda'; T=512
def vhod(A,B):
    a,b=torch.asinh(A*4)/1.5,torch.asinh(B*4)/1.5; d=b-a; return torch.stack([a,b,d*2,gau(d,1.5)*3,gau(d,5.)*4,gau(a.abs(),8.)*2],1)
def norm(I):
    """uint16 -> dolya ot fona 20 tochek, maska"""
    I=I.to(dev).float(); V=I>0; V=-F.max_pool2d(-V.float()[:,None],5,1,2)[:,0]>0; v=V.float(); g=gau(I*v,20.)/gau(v,20.).clamp(min=1e-3); return ((I/g.clamp(min=1.)-1)*v).clamp(-.95,3.),V
def sovm(A,B):
    """A,B uint16 (n,512,512) -> R_A, R_B sovmeshchennyj, maska, z"""
    a,va=norm(A); b,vb=norm(B); bp=lambda X,v:torch.sqrt((((gau(X,1.)-gau(X,6.))*v)**2).sum((1,2))/v.sum((1,2)).clamp(min=1)+1e-9); Bw,Vw,z,P=sovm_par(a,b,va,vb,md=60); V=va&Vw; k=(bp(a,V.float())/bp(Bw,V.float())).clamp(.5,2.); return a,Bw*k[:,None,None],V,z,P
def obuch(papka,maks=4000):
    """vse plitki iz papki -> (A,B,V) na processore, float16, i napravlenie/vysota Solnca"""
    from para316 import krat
    O=[];S=[];W=[];M=[]; n=0; P=pd.read_parquet(sys.argv[2] if len(sys.argv)>2 else 'uch.parquet'); K={f"{a[:-4]}__{b[:-4]}":(i,z) for a,b,i,z in zip(P.id_a,P.id_b,P.inc,P.az)}
    for f in sorted(glob.glob(papka+'/*.gotov.npz')):
        try: q=np.load(f); A,B=q['A'],q['B']
        except Exception: continue
        k='__'.join(os.path.basename(f).split('__')[:2])
        for c in range(0,len(A),12):
            a,b,v,z,_=sovm(torch.from_numpy(A[c:c+12].astype(np.int32)),torch.from_numpy(B[c:c+12].astype(np.int32))); ok=((z>12)&(v.float().mean((1,2))>.5)).cpu()
            O.append(a[ok].half().cpu()); S.append(b[ok].half().cpu()); W.append(v[ok].cpu()); M+=[K[k]+(k,)]*int(ok.sum()); n+=int(ok.sum())
        if n>=maks: break
    return torch.cat(O),torch.cat(S),torch.cat(W),M
def predmet(H,rn,inc,az):
    """predmet s ten'yu ot svoego Solnca: mnozhitel' yarkosti i maska"""
    yy,xx=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(H,device=dev).float(),indexing='ij'); y,x=rn.uniform(14,H-14,2); w=float(np.exp(rn.uniform(np.log(.7),np.log(4.)))); e=float(rn.uniform(.5,1.)); t=rn.uniform(0,3.14); c,s=math.cos(t),math.sin(t); u=(xx-x)*c+(yy-y)*s; v=-(xx-x)*s+(yy-y)*c; kv=rn.random()<.5
    telo=torch.sigmoid((1-u.abs()/w)*w*3)*torch.sigmoid((1-v.abs()/(w*e))*w*e*3) if kv else torch.sigmoid((1-torch.sqrt((u/w)**2+(v/w/e)**2))*w*3)
    h=float(w*rn.uniform(.3,1.6)); L=min(20.,h*math.tan(math.radians(min(inc,80)))); sx,sy=-math.sin(math.radians(az)),math.cos(math.radians(az)); q=((xx-x)*sx+(yy-y)*sy); p=(-(xx-x)*sy+(yy-y)*sx); ten=torch.sigmoid((w*.9-p.abs())*2.5)*torch.sigmoid(q*2)*torch.sigmoid((L+w*.7-q)*2.5); at=float(rn.choice([rn.uniform(.1,1.2),rn.uniform(-.5,-.1)],p=[.7,.3])); ash=-float(rn.uniform(.25,.75))
    m=(1+ash*ten)*(1+at*telo)-1 if rn.random()<.92 else at*telo; return m,((telo>.4)|(ten>.4)),(y,x,w,at)
def partiya(D,idk,rn,n=48,H=128,cisto=False):
    A0,B0,V0,M=D; A=[];B=[];V=[];Y=torch.zeros(n,H,H,device=dev); inf=[]
    while len(A)<n:
        i=int(idk[rn.integers(len(idk))]); y0,x0=rn.integers(0,T-H,2); v=V0[i,y0:y0+H,x0:x0+H]
        if v.float().mean()<.75: continue
        a,b=A0[i],B0[i]
        if rn.random()<.5: a,b=b,a
        A.append(a[y0:y0+H,x0:x0+H]); B.append(b[y0:y0+H,x0:x0+H]); V.append(v); inf.append((i,b,y0,x0,M[i][0],M[i][1]))
    A=torch.stack(A).to(dev).float(); B=torch.stack(B).to(dev).float(); V=torch.stack(V).to(dev).float(); E=[]
    if not cisto:
        am=torch.tensor(rn.choice([0.,.4,.9,1.6],n,p=[.4,.3,.2,.1]),device=dev).float(); P_=F.interpolate(torch.randn(n,2,5,5,device=dev),size=(H,H),mode='bicubic',align_corners=False).permute(0,2,3,1)*am[:,None,None,None]; B=varp(B,P_); V=V*(varp(V,P_,'bilinear')>.99).float()
        for i in range(n):
            u=rn.random()
            if u<.2: A[i]=gau(A[i][None],float(rn.uniform(.3,.8)))[0]
            elif u<.4: B[i]=gau(B[i][None],float(rn.uniform(.3,.8)))[0]
            k=float(rn.uniform(.75,1.3)); B[i]=B[i]*k
    for i in range(n):
        if rn.random()<.25: continue
        j,bs,y0,x0,inc,az=inf[i]
        for _ in range(int(rn.integers(1,4))):
            u=rn.random()
            if u<.4: p,m,z=predmet(H,rn,inc,az); B[i]=(1+B[i])*(1+p)-1; Y[i]=torch.maximum(Y[i],m.float()); E.append((i,)+z+(0,))
            elif u<.72:
                r=float(rn.uniform(2.5,11)); w=int(2.2*r)+2; sy,sx=rn.integers(w,T-w-1,2); S=bs[sy-w:sy+w+1,sx-w:sx+w+1].to(dev).float(); y,x=rn.integers(w,H-w,2).tolist(); Dd=B[i,y-w:y+w+1,x-w:x+w+1]; hp=lambda q:q-gau(q[None],r*.9)[0]; yy,xx=torch.meshgrid(torch.arange(-w,w+1,device=dev).float(),torch.arange(-w,w+1,device=dev).float(),indexing='ij'); m=torch.sigmoid((r-torch.sqrt(yy**2+xx**2))*1.5); d=m*(hp(S)-hp(Dd))
                if float((d.abs()*(m>.5)).max())<.10: continue
                B[i,y-w:y+w+1,x-w:x+w+1]=Dd+d; Y[i,y-w:y+w+1,x-w:x+w+1]=torch.maximum(Y[i,y-w:y+w+1,x-w:x+w+1],(m>.5).float()); E.append((i,y,x,r,float(d.abs().max()),1))
            else:
                vid=0 if u<.84 else 1; p,m,z=pyatno(H,rn,dev,vid); p=p*float(rn.uniform(.5,1.)); B[i]=(1+B[i])*(1+p)-1; Y[i]=torch.maximum(Y[i],m.float()); E.append((i,)+z+(2+vid,))
    A=A*V;B=B*V
    if not cisto:
        k=int(rn.integers(4)); f=rn.random()<.5; R=lambda z:(torch.flip(torch.rot90(z,k,(1,2)),(2,)) if f else torch.rot90(z,k,(1,2))); A,B,V,Y=[R(z) for z in (A,B,V,Y)]
    return vhod(A,B),Y*V,V,E
def uchit(D,idk,shag=3000,n=48,lr=2e-3,sek=1e9,net=None,seed=0):
    rn=np.random.default_rng(seed); net=net or Set().to(dev); o=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); t0=time.time(); L=0.
    for s in range(shag):
        l_=lr*min(1,(s+1)/200)*(.5+.5*math.cos(math.pi*s/shag))+1e-5
        for g in o.param_groups: g['lr']=l_
        X,Y,V,_=partiya(D,idk,rn,n)
        with torch.autocast('cuda',dtype=torch.bfloat16): z=net(X)
        z=z.float(); p=torch.sigmoid(z); b=F.binary_cross_entropy_with_logits(z,Y,reduction='none'); w=torch.where(Y>.5,(1-p)**1.5*4,p**1.5); l=((b*w*V).sum((1,2))/(1+Y.sum((1,2))*2+.002*128*128)).mean(); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); o.step(); L=.98*L+.02*float(l) if s else float(l)
        if s%200==0: print(time.strftime('%H:%M:%S'),'shag',s,'poteri',round(L,4),'sek',round(time.time()-t0),flush=True)
        if time.time()-t0>sek: break
    return net
def ekzamen(net,D,idk,nb=40,seed=5):
    """dolya najdennyh po vidu i razmeru pri poroge t i lozhnye na km2"""
    rn=np.random.default_rng(seed); R=[]; fa=[]; pl=0.
    for _ in range(nb):
        X,Y,V,E=partiya(D,idk,rn,48,cisto=True)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): z=net(X).float()
        z=torch.where(V>0,z,torch.full_like(z,-30.)); zm=F.max_pool2d(z[:,None],9,1,4)[:,0]
        for e in E: R.append((e[-1],e[3],abs(e[4]),float(zm[e[0],int(min(127,max(0,e[1]))),int(min(127,max(0,e[2])))])))
        y=F.max_pool2d(Y[:,None],15,1,7)[:,0]; q=torch.where(y>0,torch.full_like(z,-30.),z); pk=(F.max_pool2d(q[:,None],13,1,6)[:,0]==q)&(q>-3); fa+=q[pk].cpu().tolist(); pl+=float((V*(y==0)).sum())/1e6
    return pd.DataFrame(R,columns='vid r am t'.split()),np.array(fa),pl
if __name__=='__main__' and sys.argv[1]=='uchit':
    sys.path.insert(0,'/content/mars'); torch.backends.cudnn.benchmark=True; D=obuch('/content/mars/pu'); N=len(D[0]); im=sorted({m[2] for m in D[3]}); rn=np.random.default_rng(1); rn.shuffle(im); ek=set(im[:len(im)//6]); idk=[i for i in range(N) if D[3][i][2] not in ek]; idt=[i for i in range(N) if D[3][i][2] in ek]; print('plitok',N,'par',len(im),'na ekzamen',len(idt),flush=True); net=uchit(D,idk,int(sys.argv[3]) if len(sys.argv)>3 else 3000,sek=float(sys.argv[4]) if len(sys.argv)>4 else 1e9); torch.save(net.state_dict(),'/content/mars/net1.pt'); net.eval(); R,fa,pl=ekzamen(net,D,idt); R.to_csv('/content/mars/ekz1.csv',index=False)
    for t in (0.,1.,2.,3.,4.): print('porog',t,'lozhnyh na km2',round((fa>t).sum()/pl,3),{v:round(float((R[R.vid==v].t>t).mean()),2) for v in (0,1,2,3)},'predmety po razmeru',{f'{a}-{b}':round(float((R[(R.vid==0)&(R.r>=a)&(R.r<b)].t>t).mean()),2) for a,b in ((.7,1.),(1.,1.5),(1.5,2.5),(2.5,4.))},flush=True)
    print('KONEC',flush=True)
