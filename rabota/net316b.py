# N316: ta zhe set', no srazu dva otveta: chto poyavilos' i chto propalo (odin prohod vmesto dvuh)
import sys; sys.path.insert(0,'/content/mars'); import net316 as n1; from net316 import *
class Set2(Set):
    def __init__(s,st=None):
        super().__init__(); s.o=torch.nn.Conv2d(32,2,1); torch.nn.init.zeros_(s.o.weight); torch.nn.init.constant_(s.o.bias,-5.)
        if st is not None:
            w=st.pop('o.weight'); b=st.pop('o.bias'); s.load_state_dict(st,strict=False); s.o.weight.data[:1]=w; s.o.bias.data[:1]=b
    def forward(s,x):
        L=[]
        for i,b in enumerate(s.e):
            x=b(x); L.append(x)
            if i<len(s.e)-1: x=F.avg_pool2d(x,2)
        for i in reversed(range(len(s.d))): x=s.d[i](torch.cat([L[i],F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)],1))
        return s.o(x)
def vhod2(A,B):
    a,b=torch.asinh(A*4)/1.5,torch.asinh(B*4)/1.5; d=b-a; return torch.stack([a,b,d*2,gau(d,1.5)*3,gau(d,5.)*4,gau((a.abs()+b.abs())/2,8.)*2],1)
def partiya2(D,idk,rn,n=48,cisto=False):
    sv=n1.vhod; n1.vhod=lambda A,B:(A,B)
    try: (A,B),Y,V,E=n1.partiya(D,idk,rn,n,cisto=cisto)
    finally: n1.vhod=sv
    sw=torch.tensor(rn.random(n)<.5,device=dev); s_=sw[:,None,None]; A2=torch.where(s_,B,A); B2=torch.where(s_,A,B); Y2=torch.zeros(n,2,*Y.shape[1:],device=dev); i=torch.arange(n,device=dev); Y2[i,sw.long()]=Y; return vhod2(A2,B2),Y2,V,E,sw
def uchit2(D,idk,shag,net,n=48,lr=1.5e-3,seed=0):
    rn=np.random.default_rng(seed); o=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); t0=time.time(); L=0.
    for s in range(shag):
        l_=lr*min(1,(s+1)/100)*(.5+.5*math.cos(math.pi*s/shag))+1e-5
        for g in o.param_groups: g['lr']=l_
        X,Y,V,_,_=partiya2(D,idk,rn,n)
        with torch.autocast('cuda',dtype=torch.bfloat16): z=net(X)
        z=z.float(); p=torch.sigmoid(z); b=F.binary_cross_entropy_with_logits(z,Y,reduction='none'); w=torch.where(Y>.5,(1-p)**1.5*4,p**1.5); l=((b*w*V[:,None]).sum((2,3)).sum(1)/(1+Y.sum((1,2,3))*2+.002*128*128)).mean(); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); o.step(); L=.98*L+.02*float(l) if s else float(l)
        if s%200==0: print(time.strftime('%H:%M:%S'),'shag',s,'poteri',round(L,4),'sek',round(time.time()-t0),flush=True)
        if s%500==499: torch.save(net.state_dict(),'/content/mars/net2_t.pt')
    return net
def ekz2(net,D,idk,nb=40,seed=5):
    rn=np.random.default_rng(seed); R=[]; fa=[]; pl=0.
    for _ in range(nb):
        X,Y,V,E,sw=partiya2(D,idk,rn,48,cisto=True)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): z=net(X).float()
        z=torch.where(V[:,None]>0,z,torch.full_like(z,-30.)); zm=F.max_pool2d(z,9,1,4); sw=sw.long().cpu().numpy()
        for e in E: q=lambda c: float(zm[e[0],c,int(min(127,max(0,e[1]))),int(min(127,max(0,e[2])))]); R.append((e[-1],e[3],abs(e[4]),q(int(sw[e[0]])),q(1-int(sw[e[0]]))))
        y=F.max_pool2d(Y.amax(1)[:,None],15,1,7); q=torch.where(y>0,torch.full_like(z,-30.),z); pk=(F.max_pool2d(q,13,1,6)==q)&(q>-3); fa+=q[pk].cpu().tolist(); pl+=float((V*(y[:,0]==0)).sum())/1e6
    return pd.DataFrame(R,columns='vid r am t t_obr'.split()),np.array(fa),pl
if __name__=='__main__':
    # net316b.py uch <uch.parquet> <shagov> <otkuda.pt> <kuda.pt>
    torch.backends.cudnn.benchmark=True; D=obuch('/content/mars/pu'); N=len(D[0]); im=sorted({m[2] for m in D[3]}); rn=np.random.default_rng(1); rn.shuffle(im); ek=set(im[:len(im)//6]); idk=[i for i in range(N) if D[3][i][2] not in ek]; idt=[i for i in range(N) if D[3][i][2] in ek]; print('plitok',N,'par',len(im),'na ekzamen',len(idt),flush=True)
    net=Set2(torch.load(sys.argv[4])).to(dev); uchit2(D,idk,int(sys.argv[3]),net); torch.save(net.state_dict(),sys.argv[5]); net.eval(); R,fa,pl=ekz2(net,D,idt); R.to_csv(sys.argv[5][:-3]+'_ekz.csv',index=False)
    for t in (0.,1.,2.,3.,4.): print('porog',t,'lozhnyh na km2',round((fa>t).sum()/pl,3),{v:round(float((R[R.vid==v].t>t).mean()),2) for v in (0,1,2,3)},'predmety po razmeru',{f'{a}-{b}':round(float((R[(R.vid==0)&(R.r>=a)&(R.r<b)].t>t).mean()),2) for a,b in ((.7,1.),(1.,1.5),(1.5,2.5),(2.5,4.))},'obratnyj otvet',round(float((R.t_obr>t).mean()),3),flush=True)
    print('KONEC',flush=True)
