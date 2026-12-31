# N290: ekzamen. python3 ekz290.py <set.pt> -> dolya najdennyh podlozhennyh po razmeru i kontrastu pri dannoj chastote lozhnyh
import sys,json,time,numpy as np,torch; sys.path.insert(0,'/content/mars'); import set290 as S,figury as G,uchit290b as U
D='cuda'; X=np.load('/content/mars/ekz.npz')['x']; m=S.Set().to(D).eval().to(memory_format=torch.channels_last); m.load_state_dict(torch.load(sys.argv[1])); g=torch.Generator(device=D).manual_seed(7); R=S.Risov(); N=len(X)
def skor(x):
    o=S.norma(x)[:,:,32:-32,32:-32]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): return m(o.contiguous(memory_format=torch.channels_last)).float()
def fon():
    r=[]
    for i in range(0,N,192): r.append(skor(torch.from_numpy(X[i:i+192].astype(np.int32)).to(D).float()).flatten(1).amax(1))
    return torch.cat(r).cpu().numpy()
f=np.sort(fon())[::-1]; P={q:f[max(0,int(q*len(f))-1)] for q in (.01,.003,.001,.0003)}; print('kuskov fona',len(f),'porogi',{k:round(float(v),2) for k,v in P.items()},'max',f[:10].round(2))
for vid in (1,0):
    Z=G.nabor((991+vid,6000,vid)); H,PP=U.sklad(R,Z,g); o=np.argsort(((Z[0][:,:,0]<90).sum(1)+(Z[1][:,:,0]<90).sum(1)*.6+(Z[3][:,:,0,2]>-50).sum(1)*3+(Z[2][:,:,0]<90).sum(1)*3)); T=Z[6][o]; O=[]
    for A in (1.,1.5,2.,3.,5.):
        r=np.random.default_rng(int(A*10)); j=r.permutation(6000)
        for i in range(0,6000,150):
            q=j[i:i+150]; x=torch.from_numpy(X[r.integers(0,N,len(q))].astype(np.int32)).to(D).float(); p=PP[torch.from_numpy(q).to(D)]; c,_,_,er=U.sostav(R,x,H[torch.from_numpy(q).to(D)],p,torch.full((len(q),),vid,device=D),g,.0,A); l=skor(c); k=((p[:,1:3]+128)/16).long().clamp(0,15); best=torch.full((len(q),),-99.,device=D)
            for dy in (-2,-1,0,1,2):
                for dx in (-2,-1,0,1,2): best=torch.maximum(best,l[torch.arange(len(q),device=D),(k[:,1]+dy).clamp(0,15),(k[:,0]+dx).clamp(0,15)])
            O+=list(zip([A]*len(q),p[:,0].cpu().numpy(),T[q],er.cpu().numpy(),best.cpu().numpy()))
    O=np.array(O); np.save('/content/mars/ekz_%d.npy'%vid,O)
    print('\n==','postroyki' if vid else 'priroda (lozhnye)'); 
    for q,t in P.items():
        print('pri lozhnyh',q,'na kusok:',' '.join('A=%.1f:%.2f'%(A,(O[O[:,0]==A,4]>t).mean()) for A in (1.,1.5,2.,3.,5.)))
    t=P[.001]; 
    if vid:
        print('razmer (px po 2 m) x kontrast, porog 0.001'); 
        for a,b in ((18,30),(30,50),(50,80),(80,130),(130,236)): print(a,b,' '.join('%.2f'%((O[(O[:,0]==A)&(O[:,1]>=a)&(O[:,1]<b),4]>t).mean()) for A in (1.,1.5,2.,3.,5.)))
    F=G.POST if vid else G.PRIR; s=O[O[:,0]==3.]; print('po tipam (A=3):',{F[k].__name__+str(k):round(float((s[s[:,2]==k,4]>t).mean()),2) for k in range(len(F))})
