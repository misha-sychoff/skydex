# N320 net320.py : set' dlya Luny. To zhe, chto net316b, plyus sed'moj vhod (raznost', sglazhennaya na 12 tochek), fon 40 tochek i podlozhennye udary:
# chasha kratera so svoej ten'yu, blizhnij i dal'nij oreoly s luchami. Uchitsya na nastoyashchih parah NAC.
import sys,os,glob,time,math,json; import net316 as n1; from net316 import *; from net316b import Set2; import set313 as s3
SF=40.
def gf(x,s):
    p=4 if s>=16 else 2; y=F.avg_pool2d(x[:,None],p)[:,0]; return F.interpolate(gau(y,math.sqrt(s*s-(p*p-1)/12.-p*p/6.)/p)[:,None],scale_factor=p,mode='bilinear',align_corners=False)[:,0]
def normL(I,s=None):
    s=s or SF; V=I>0; V=-F.max_pool2d(-V.float()[:,None],5,1,2)[:,0]>0; v=V.float(); g=gf(I*v,s)/gf(v,s).clamp(min=1e-3); return ((I/g.clamp(min=1.)-1)*v).clamp(-.95,3.),V
class Set3(Set2):
    def __init__(s,st=None):
        Set.__init__(s,vh=7); s.o=torch.nn.Conv2d(32,2,1); torch.nn.init.zeros_(s.o.weight); torch.nn.init.constant_(s.o.bias,-5.)
        if st is not None:
            z={}
            for k,v in st.items():
                v=v.float() if v.is_floating_point() else v
                if v.ndim==4 and v.shape[1]==6: v=torch.cat([v,torch.zeros_like(v[:,:1])],1)
                z[k]=v
            print('vesa',s.load_state_dict(z,strict=False))
def vhod3(A,B):
    a,b=torch.asinh(A*4)/1.5,torch.asinh(B*4)/1.5; d=b-a; return torch.stack([a,b,d*2,gau(d,1.5)*3,gau(d,5.)*4,gau((a.abs()+b.abs())/2,8.)*2,gau(d,12.)*8],1)
def udar(H,rn,inc,az):
    """svezhij udar: mnozhitel' yarkosti, maska, (y,x,r kratera v tochkah,sila)"""
    yy,xx=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(H,device=dev).float(),indexing='ij'); y,x=rn.uniform(10,H-10,2); rc=float(np.exp(rn.uniform(np.log(.6),np.log(9.)))); dx,dy=xx-x,yy-y; r=torch.sqrt(dx**2+dy**2)+1e-3; th=torch.atan2(dy,dx)
    sx,sy=-math.sin(math.radians(az)),math.cos(math.radians(az)); q=(dx*sx+dy*sy)/rc; ch=torch.sigmoid((1-r/rc)*max(rc,1.)*3); k=float(rn.uniform(.2,.9))*min(1.5,math.tan(math.radians(min(inc,70)))); m=(1+ch*(k*q).clamp(-.85,1.2)*min(1.,rc/1.2))
    luch=torch.zeros_like(th)
    for n in range(1,7): luch=luch+float(rn.normal(0,1.)/n**.5)*torch.cos(n*th+float(rn.uniform(0,6.28)))
    luch=torch.exp(float(rn.uniform(0,.6))*luch); 
    if rn.random()<.25: u=float(rn.uniform(0,6.28)); luch=luch*torch.sigmoid((1-torch.cos(th-u)-float(rn.uniform(.3,1.)))*6)
    R1=max(1.5,rc*float(rn.uniform(1.6,4.5))); a1=float(rn.choice([-1,1],p=[.45,.55]))*float(np.exp(rn.uniform(np.log(.04),np.log(.45)))); p1=float(rn.uniform(1.,3.)); o1=a1*torch.exp(-(r/(R1*luch.clamp(.3,3.)))**p1)
    R2=min(34.,max(4.,rc*float(rn.uniform(6,20)))); a2=float(rn.choice([-1,1],p=[.5,.5]))*float(np.exp(rn.uniform(np.log(.012),np.log(.10)))) if rn.random()<.75 else 0.; o2=a2*torch.exp(-(r/(R2*luch.clamp(.5,2.)))**float(rn.uniform(1.,2.)))
    m=m*(1+o1).clamp(min=.2)*(1+o2)-1; f=(r<max(1.5,rc*1.1))|((o1.abs()>.35*abs(a1))&(r<max(R1*1.2,2.))); return m,f,(float(y),float(x),rc,a1)
def gruzit(papka,P,maks=3200,na=26,seed=0):
    rn=np.random.default_rng(seed); O=[];S=[];W=[];M=[];n=0; K={f"{a[:-4]}__{b[:-4]}":(i,z) for a,b,i,z in zip(P.id_a,P.id_b,P.inc,P.az)}; L=sorted(glob.glob(papka+'/*.gotov.npz')); rn.shuffle(L)
    for f in L:
        try: q=np.load(f); A,B=q['A'],q['B']
        except Exception: continue
        k='__'.join(os.path.basename(f).split('__')[:2]); 
        if k not in K: continue
        ix=np.sort(rn.choice(len(A),min(na,len(A)),replace=False)); A,B=A[ix],B[ix]
        for c in range(0,len(A),8):
            a,va=normL(torch.from_numpy(A[c:c+8]).to(dev).float()); b,vb=normL(torch.from_numpy(B[c:c+8]).to(dev).float()); bp=lambda X,v:torch.sqrt((((gau(X,1.)-gau(X,6.))*v)**2).sum((1,2))/v.sum((1,2)).clamp(min=1)+1e-9); Bw,Vw,z,_=s3.sovm_par(a,b,va,vb,md=60); V=va&Vw; kk=(bp(a,V.float())/bp(Bw,V.float())).clamp(.5,2.); b=Bw*kk[:,None,None]; ok=((z>12)&(V.float().mean((1,2))>.5)).cpu()
            O.append(a[ok].half().cpu()); S.append(b[ok].half().cpu()); W.append(V[ok].cpu()); M+=[K[k]+(k,)]*int(ok.sum()); n+=int(ok.sum())
        if n>=maks: break
    return torch.cat(O),torch.cat(S),torch.cat(W),M
def partiya3(D,idk,rn,n=40,H=160,cisto=False):
    A0,B0,V0,M=D; A=[];B=[];V=[];Y=torch.zeros(n,2,H,H,device=dev); inf=[]; E=[]
    while len(A)<n:
        i=int(idk[rn.integers(len(idk))]); y0,x0=rn.integers(0,T-H,2); v=V0[i,y0:y0+H,x0:x0+H]
        if v.float().mean()<.75: continue
        A.append(A0[i,y0:y0+H,x0:x0+H]); B.append(B0[i,y0:y0+H,x0:x0+H]); V.append(v); inf.append((i,M[i][0],M[i][1]))
    A=torch.stack(A).to(dev).float(); B=torch.stack(B).to(dev).float(); V=torch.stack(V).to(dev).float()
    if not cisto:
        am=torch.tensor(rn.choice([0.,.3,.7,1.2],n,p=[.45,.3,.17,.08]),device=dev).float(); P_=F.interpolate(torch.randn(n,2,5,5,device=dev),size=(H,H),mode='bicubic',align_corners=False).permute(0,2,3,1)*am[:,None,None,None]; B=varp(B,P_); V=V*(varp(V,P_,'bilinear')>.99).float(); B=B*torch.tensor(rn.uniform(.85,1.18,n),device=dev).float()[:,None,None]
    for i in range(n):
        if rn.random()<.2: continue
        _,inc,az=inf[i]
        for _ in range(int(rn.integers(1,4))):
            u=rn.random(); st=int(rn.random()<.5)   # 0: poyavilos' v B, 1: propalo (est' tol'ko v A)
            if u<.66: p,m,z=udar(H,rn,inc,az); vid=0
            elif u<.86: p,m,z=n1.predmet(H,rn,inc,az); vid=1
            else: p,m,z=s3.pyatno(H,rn,dev,0 if u<.93 else 1); p=p*float(rn.uniform(.4,1.)); vid=2
            X=B if st==0 else A; X[i]=(1+X[i])*(1+p)-1; Y[i,st]=torch.maximum(Y[i,st],m.float()); E.append((i,st)+tuple(z)+(vid,))
    A=A*V;B=B*V
    if not cisto:
        k=int(rn.integers(4)); f=rn.random()<.5; R=lambda z:(torch.flip(torch.rot90(z,k,(-2,-1)),(-1,)) if f else torch.rot90(z,k,(-2,-1))); A,B,V,Y=[R(z) for z in (A,B,V,Y)]
    return vhod3(A,B),Y*V[:,None],V,E
def uchit3(D,idk,shag,net,n=40,lr=1.5e-3,seed=0,kuda='net3_t.pt'):
    rn=np.random.default_rng(seed); o=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); t0=time.time(); L=0.
    for s in range(shag):
        l_=lr*min(1,(s+1)/100)*(.5+.5*math.cos(math.pi*s/shag))+1e-5
        for g in o.param_groups: g['lr']=l_
        X,Y,V,_=partiya3(D,idk,rn,n)
        with torch.autocast('cuda',dtype=torch.bfloat16): z=net(X)
        z=z.float(); p=torch.sigmoid(z); b=F.binary_cross_entropy_with_logits(z,Y,reduction='none'); w=torch.where(Y>.5,(1-p)**1.5*4,p**1.5); l=((b*w*V[:,None]).sum((2,3)).sum(1)/(1+Y.sum((1,2,3))*2+.002*160*160)).mean(); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); o.step(); L=.98*L+.02*float(l) if s else float(l)
        if s%200==0: print(time.strftime('%H:%M:%S'),'shag',s,'poteri',round(L,4),'sek',round(time.time()-t0),flush=True)
        if s%500==499: torch.save(net.state_dict(),kuda)
    return net
def ekz3(net,D,idk,nb=50,seed=5):
    rn=np.random.default_rng(seed); R=[]; fa=[]; pl=0.
    for _ in range(nb):
        X,Y,V,E=partiya3(D,idk,rn,40,cisto=True)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): z=net(X).float()
        z=torch.where(V[:,None]>0,z,torch.full_like(z,-30.)); zm=F.max_pool2d(z,9,1,4)
        for e in E: R.append((e[-1],e[4],abs(e[5]),float(zm[e[0],e[1],int(min(159,max(0,e[2]))),int(min(159,max(0,e[3])))])))
        y=F.max_pool2d(Y.amax(1)[:,None],21,1,10); q=torch.where(y>0,torch.full_like(z,-30.),z); pk=(F.max_pool2d(q,13,1,6)==q)&(q>-3); fa+=q[pk].cpu().tolist(); pl+=float((V*(y[:,0]==0)).sum())*1.2*1.2/1e6
    return pd.DataFrame(R,columns='vid r am t'.split()),np.array(fa),pl
if __name__=='__main__':
    # net320.py uch <spisok.parquet> <papka plitok> <shagov> <otkuda.pt> <kuda.pt>
    torch.backends.cudnn.benchmark=True; P=pd.read_parquet(sys.argv[2]); D=gruzit(sys.argv[3],P); N=len(D[0]); im=sorted({m[2] for m in D[3]}); rn=np.random.default_rng(1); rn.shuffle(im); ek=set(im[:max(2,len(im)//7)]); idk=[i for i in range(N) if D[3][i][2] not in ek]; idt=[i for i in range(N) if D[3][i][2] in ek]; print(time.strftime('%H:%M:%S'),'plitok',N,'par',len(im),'na ekzamen',len(idt),flush=True)
    net=Set3(torch.load(sys.argv[5],map_location=dev)).to(dev); uchit3(D,idk,int(sys.argv[4]),net,kuda=sys.argv[6][:-3]+'_t.pt'); torch.save({k:(v.half() if v.is_floating_point() else v) for k,v in net.state_dict().items()},sys.argv[6]); net.eval(); R,fa,pl=ekz3(net,D,idt); R.to_csv(sys.argv[6][:-3]+'_ekz.csv',index=False)
    for t in (0.,1.,2.,3.,4.): print('porog',t,'lozhnyh na km2',round((fa>t).sum()/pl,3),'udary po radiusu',{f'{a}-{b}':round(float((R[(R.vid==0)&(R.r>=a)&(R.r<b)].t>t).mean()),2) for a,b in ((.6,1.),(1.,1.6),(1.6,2.5),(2.5,4.),(4.,9.))},'predmety',round(float((R[R.vid==1].t>t).mean()),2),flush=True)
    print('KONEC',flush=True)
