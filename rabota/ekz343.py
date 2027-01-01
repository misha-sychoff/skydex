# N343 ekz343.py : ekzamen s vlozhennymi sobytiyami: fizicheskoe vychitanie protiv seti na odnih i teh zhe pikselyah
# python3 ekz343.py <vyh.json> <set.pt|-> <yacheika.npz> ...
import sys,json,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/content/ps'); import fiz343 as FZ,set343 as ST,isk343 as IS
dev=FZ.dev
def zvezda(fw,dx,dy,n=13,be=3.):
    a=fw/2/np.sqrt(2**(1/be)-1); o=5; c=n//2; v=(np.arange(n*o)+.5)/o-c-.5; X,Y=np.meshgrid(v,v); p=(1+((X-dx)**2+(Y-dy)**2)/a**2)**-be; return p.reshape(n,o,n,o).mean((1,3))/p.mean()/n/n
def pyatno(sg,n=None): n=n or int(6*sg)//2*2+1; v=np.arange(n)-n//2; X,Y=np.meshgrid(v,v); return np.exp(-(X*X+Y*Y)/2/sg**2)
def vlozhit(ku,rng,nv=250,nn=120,np_=40):
    """tri vida: vspyshka v odnom kadre; novaya tochka na odin sezon; protyazhennoe pyatno na odin sezon. mesta: lyubye, ryadom s yarkoj zvezdoj (4-12"), na istochnike"""
    kad=ku.kad; H,W,N=ku.H,ku.W,ku.N; D={i:[] for i in range(N)}; L=[]; t=np.array([k['mjd'] for k in kad]); o=np.argsort(t); sz=np.zeros(N,int); k=0
    for a,b in zip(o[:-1],o[1:]):
        if t[b]-t[a]>90: k+=1
        sz[b]=k
    m=ku.med; s0=torch.stack([1/torch.sqrt(ku.S0[c].median().clamp(min=1e-12)) for c in range(5)]); sn=(m/s0[:,None,None]).max(0).values; z=F.max_pool2d(sn[None,None],5,1,2)[0,0]; br=torch.nonzero((sn==z)&(sn>300)).cpu().numpy(); ist=torch.nonzero((sn==z)&(sn>8)&(sn<150)).cpu().numpy()
    def mesto(kl):
        for _ in range(200):
            if kl=='lyuboe': y,x=rng.uniform(40,H-40),rng.uniform(40,W-40)
            elif kl=='u_yarkoj' and len(br): q=br[rng.integers(len(br))]; r,a=rng.uniform(4,12),rng.uniform(0,2*np.pi); y,x=q[0]+r*np.sin(a),q[1]+r*np.cos(a)
            elif len(ist): q=ist[rng.integers(len(ist))]; y,x=q[0]+rng.normal(0,.3),q[1]+rng.normal(0,.3)
            else: return None
            if 40<y<H-40 and 40<x<W-40 and all((y-e['y'])**2+(x-e['x'])**2>30**2 for e in L): return y,x
        return None
    def dobav(i,y,x,f,p,sh=True):
        a,b=int(round(y)),int(round(x)); n=p.shape[0]; z=f*p; q=kad[i]; z=z+(rng.normal(0,1,z.shape)*np.sqrt(np.clip(z,0,None)*q['k']/max(q['gain'],.3)) if sh else 0); D[i].append((a-n//2,b-n//2,torch.tensor(z,dtype=torch.float32,device=dev)))
    KL=('lyuboe','u_yarkoj','na_istochnike')
    for j in range(nv):
        kl=KL[j%3]; q=mesto(kl)
        if q is None: continue
        i=int(rng.integers(N)); mg=rng.uniform(17.5,23); y,x=q; a,b=int(round(y)),int(round(x))
        if bool(ku.bad[i,a,b]): continue
        dobav(i,y,x,10**(.4*(23.9-mg)),zvezda(kad[i]['see'],x-b,y-a)); L.append(dict(v='vsp',kl=kl,y=y,x=x,i=i,mag=mg))
    SZ=[a for a in range(k+1) if (sz==a).sum()>=6]
    for j in range(nn):
        kl=KL[j%3]; q=mesto(kl)
        if q is None or not SZ: continue
        a=int(SZ[rng.integers(len(SZ))]); mg=rng.uniform(19,24.5); y,x=q
        for i in np.flatnonzero(sz==a): dobav(int(i),y,x,10**(.4*(23.9-mg)),zvezda(kad[i]['see'],x-int(round(x)),y-int(round(y))))
        L.append(dict(v='nov',kl=kl,y=y,x=x,i=a,mag=mg))
    for j in range(np_):
        q=mesto('lyuboe')
        if q is None or not SZ: continue
        a=int(SZ[rng.integers(len(SZ))]); mg=rng.uniform(24,28); sg=float(rng.choice([4,8,16])); y,x=q; p=pyatno(sg)
        if not (p.shape[0]//2+2<y<H-p.shape[0]//2-2 and p.shape[0]//2+2<x<W-p.shape[0]//2-2): continue
        for i in np.flatnonzero(sz==a): dobav(int(i),y,x,10**(.4*(23.9-mg)),p,False)
        L.append(dict(v='pyat',kl='lyuboe',y=y,x=x,i=a,mag=mg,sg=sg))
    return D,L
def schitat(O,L,G):
    """znachimost' na mestah vlozhenij i trevogi na ostal'nom nebe (S>5) po trem klassam mest"""
    st=torch.sinh(G.st.float()*3).max(0).values; T=F.max_pool2d(st[None,None],5,1,2)[0,0]; Ty=F.max_pool2d(st[None,None],25,1,12)[0,0]; klass=torch.where(T>5,2,torch.where(Ty>300,1,0)); zap=torch.zeros(G.H,G.W,dtype=torch.bool,device=dev)
    for e in L: a,b=int(round(e['y'])),int(round(e['x'])); r=int(3*e.get('sg',0))+8; zap[max(0,a-r):a+r+1,max(0,b-r):b+r+1]=True
    pl=[float(((klass==c)&~zap).sum())/3600**2 for c in range(3)]; V=[]; AL=[]
    def bliz(S,e,r=1): a,b=int(round(e['y'])),int(round(e['x'])); return float(S[a-r:a+r+1,b-r:b+r+1].max())
    for i in range(G.N):
        S=O.f[i].float()*O.w[i].float(); q=IS.lokmax(torch.where(zap,0.,S),5.); AL+=[('vsp',int(klass[y,x]),round(float(S[y,x]),2)) for y,x in q.tolist()] if len(q)<20000 else []
        for e in L:
            if e['v']=='vsp' and e['i']==i: V.append(dict(e,S=bliz(S,e)))
    for a in range(O.ns):
        I=np.flatnonzero(O.sez==a).tolist()
        if len(I)<6: continue
        f,S,S1,n=O.grupp(I); S=torch.where(n>=3,torch.minimum(S,S1*1.4),0.); q=IS.lokmax(torch.where(zap,0.,S),5.); AL+=[('nov',int(klass[y,x]),round(float(S[y,x]),2)) for y,x in q.tolist()]
        for e in L:
            if e['v']=='nov' and e['i']==a: V.append(dict(e,S=bliz(S,e)))
        q=O.Q[a]; r=torch.where(q>0,O.R[a]/q.clamp(min=1e-20),0.); ok=(q>.3*q.median())&(F.max_pool2d(st[None,None],9,1,4)[0,0]<12)
        for sg in (4,8,16):
            kk=int(3*sg)//2*2+1; x=torch.arange(kk,device=dev)-kk//2; g=torch.exp(-x**2/2./sg**2); g=g/g.sum(); w=torch.where(ok,q,0.); cv=lambda m:F.conv2d(F.conv2d(m[None,None],g.view(1,1,-1,1),padding=(kk//2,0)),g.view(1,1,1,-1),padding=(0,kk//2))[0,0]; A=cv(w*r.clamp(-5,5)); B=cv(w); good=B>.35*q.median(); m=torch.where(good,A/B.clamp(min=1e-20),0.); m=m-m[good].median(); Z=torch.where(good,m/(1.4826*m[good].abs().median()),0.)
            AL+=[('pyat%d'%sg,0,round(float(Z[y,x]),2)) for y,x in IS.lokmax(torch.where(zap,0.,Z),4.,sg).tolist()]
            for e in L:
                if e['v']=='pyat' and e['i']==a and e['sg']==sg: V.append(dict(e,S=bliz(Z,e,2)))
    return V,AL,pl
def main():
    vyh,nf=sys.argv[1:3]; net=ST.vzyat(nf) if nf!='-' else None; R=[]
    for nm in sys.argv[3:]:
        rng=np.random.default_rng(abs(hash(nm.split('/')[-1]))%2**32 if False else sum(map(ord,nm.split('/')[-1]))); t0=time.time(); ku=FZ.Kub(nm); ku.stopki(); D,L=vlozhit(ku,rng); del ku; torch.cuda.empty_cache() if dev=='cuda' else None
        for dt,vv in ((.02,('vsp',)),(200.,('nov','pyat'))):
            G=ST.Gotov(nm,dt=dt,vlozh=D)
            for me,n_ in (('fiz',None),('set',net)):
                if me=='set' and net is None: continue
                with torch.no_grad(): O=IS.Ostatki(G,n_,ST); V,A,pl=schitat(O,[e for e in L],G)
                V=[e for e in V if e['v'] in vv]; A=[a for a in A if a[0][:3] in [v[:3] for v in vv]]; R.append(dict(nm=nm.split('/')[-1],me=me,dt=dt,V=V,A=A,pl=pl,N=G.N)); del O
            del G; torch.cuda.empty_cache() if dev=='cuda' else None
        print(nm.split('/')[-1],round(time.time()-t0),'s',flush=True); json.dump(R,open(vyh,'w'))
if __name__=='__main__': main()
