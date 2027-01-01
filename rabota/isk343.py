# N343 isk343.py : iz ostatkov kadrov - sobytiya: vspyshka v odnom kadre, noch', sezon, stupen' (poyavilos'/propalo), protyazhennoe pyatno
import sys,json,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/content/ps'); import fiz343 as FZ
def lokmax(S,por,r=2):
    m=F.max_pool2d(S[None,None],2*r+1,1,r)[0,0]; return torch.nonzero((S==m)&(S>por))
class Ostatki:
    """potok tochki f i 1/oshibka w v kazhdom kadre i pikselle; rs - summy ostatkov po sezonam dlya protyazhennyh pyaten"""
    def __init__(s,G,net=None,ST=None,sut=None):
        ku=G.ku; s.G=G; N,H,W=G.N,G.H,G.W; dev=G.u.device; s.f=torch.zeros(N,H,W,dtype=torch.float16,device=dev); s.w=torch.zeros(N,H,W,dtype=torch.float16,device=dev); t=ku.t.cpu().numpy(); o=np.argsort(t); sz=np.zeros(N,int); k=0
        for a,b in zip(o[:-1],o[1:]):
            if t[b]-t[a]>90: k+=1
            sz[b]=k
        s.sez=sz; s.ns=k+1; no=np.zeros(N,int); k=0
        for a,b in zip(o[:-1],o[1:]):
            if t[b]-t[a]>.4: k+=1
            no[b]=k
        s.noch=no; s.nn=k+1; s.R=torch.zeros(s.ns,H,W,device=dev); s.Q=torch.zeros(s.ns,H,W,device=dev); s.ras=[]
        for i in range(N):
            g=G.g[i]; S=G.s[i].float()*g; ok=G.ok[i]
            if net is None: r=G.u[i].float(); v=G.vf[i].float()**2; vm=None; rr=r*S; var=v*S*S
            else: r,v0,vm=ST.ostatok(net,G,i); rr=r*S; var=(v0+vm)*S*S
            P=FZ.psf(float(ku.see[i])); f,sn,e=FZ.filtr(torch.where(ok,rr,0.),torch.where(ok,var,1e12),ok,P); fin=torch.isfinite(e)&(e<1e6)
            # razbros S na pustom nebe -> popravka shuma na korrelyaciyu pikselej
            j=fin&(G.T[i]<1.5); q=sn[j][::7]; c=float(1.4826*(q-q.median()).abs().median()) if len(q)>1000 else 1.; c=max(c,.8); s.ras.append(c)
            s.f[i]=torch.where(fin,f,0.).clamp(-6e4,6e4).half(); s.w[i]=torch.where(fin,1/(e*c),0.).clamp(max=6e4).half(); a=int(sz[i]); ww=torch.where(ok,1/var,0.); s.R[a]+=ww*rr; s.Q[a]+=ww
    def grupp(s,I,rob=True):
        """srednee po kadram I s vesami; rob: bez samogo bol'shogo vklada (zashchita ot kosm. chasticy)"""
        f=s.f[I].float(); w2=s.w[I].float()**2; A=(f*w2).sum(0); B=w2.sum(0); n=(w2>0).sum(0); S=A/torch.sqrt(B.clamp(min=1e-20))
        if rob and len(I)>1:
            # S bez kadra s naibol'shim vkladom togo zhe znaka
            z=f*torch.sqrt(w2); sg=torch.sign(S)[None]; k=(z*sg).argmax(0,keepdim=True); A1=A-(f*w2).gather(0,k)[0]; B1=B-w2.gather(0,k)[0]; S1=A1/torch.sqrt(B1.clamp(min=1e-20)); return A/B.clamp(min=1e-20),S,S1,n
        return A/B.clamp(min=1e-20),S,S,n
def sobytiya(O,p1=8.,pn=7.,ps=7.,pst=8.,pp=6.,maxi=4000):
    G=O.G; ku=G.ku; E=[]; st=torch.sinh(G.st.float()*3); T=torch.stack([G.T[i].float() for i in range(0,1)])[0]*0
    # skol'ko zvezdy v stopke na etom meste: maksimum po fil'tram S/N stopki v 3x3
    T=F.max_pool2d(st.max(0).values[None,None],5,1,2)[0,0]; Ty=F.max_pool2d(st.max(0).values[None,None],25,1,12)[0,0]
    def dob(vid,L,S,f,**k):
        for y,x in L[:maxi].tolist(): E.append(dict(v=vid,y=y,x=x,S=round(float(S[y,x]),2),f=round(float(f[y,x]),3),T=round(float(T[y,x]),1),Ty=round(float(Ty[y,x]),1),**{a:(round(float(b[y,x]),2) if torch.is_tensor(b) else b) for a,b in k.items()}))
    for i in range(G.N):
        f=O.f[i].float(); S=f*O.w[i].float()
        for z in (1,-1): dob('kadr',lokmax(z*S,p1),S,f,i=i,zn=z)
    for a in range(O.nn):
        I=np.flatnonzero(O.noch==a).tolist()
        if len(I)<2: continue
        f,S,S1,n=O.grupp(I); 
        for z in (1,-1): dob('noch',lokmax(torch.where(n>=2,torch.minimum(z*S,z*S1*1.6),0.),pn),S,f,i=a,S1=S1,n=n,zn=z)
    for a in range(O.ns):
        I=np.flatnonzero(O.sez==a).tolist()
        if len(I)<3: continue
        f,S,S1,n=O.grupp(I)
        for z in (1,-1): dob('sezon',lokmax(torch.where(n>=3,torch.minimum(z*S,z*S1*1.4),0.),ps),S,f,i=a,S1=S1,n=n,zn=z)
    # stupen': srednee posle minus srednee do, po granicam sezonov
    for a in range(1,O.ns):
        I=np.flatnonzero(O.sez<a).tolist(); J=np.flatnonzero(O.sez>=a).tolist()
        if len(I)<4 or len(J)<4: continue
        f0,S0,_,n0=O.grupp(I,False); f1,S1,_,n1=O.grupp(J,False); w0=(O.w[I].float()**2).sum(0); w1=(O.w[J].float()**2).sum(0); D=f1-f0; Z=D/torch.sqrt(1/w0.clamp(min=1e-20)+1/w1.clamp(min=1e-20)); Z=torch.where((n0>=4)&(n1>=4),Z,0.)
        for z in (1,-1): dob('stup',lokmax(z*Z,pst),Z,D,i=a,zn=z)
    # protyazhennye pyatna: ostatok sezona bez zvezd, sglazhennyj
    for a in range(O.ns):
        if (O.sez==a).sum()<4: continue
        q=O.Q[a]; r=torch.where(q>0,O.R[a]/q.clamp(min=1e-20),0.); ok=(q>.3*q.median())&(F.max_pool2d(st.max(0).values[None,None],9,1,4)[0,0]<12)
        for sg in (4,8,16):
            k=int(3*sg)//2*2+1; x=torch.arange(k,device=r.device)-k//2; g=torch.exp(-x**2/2./sg**2); g=g/g.sum(); w=torch.where(ok,q,0.); cv=lambda m:F.conv2d(F.conv2d(m[None,None],g.view(1,1,-1,1),padding=(k//2,0)),g.view(1,1,1,-1),padding=(0,k//2))[0,0]
            A=cv(w*r.clamp(-5,5)); B=cv(w); good=B>.35*q.median(); m=torch.where(good,A/B.clamp(min=1e-20),0.); m=m-m[good].median(); s=1.4826*m[good].abs().median(); Z=torch.where(good,m/s,0.)
            for z in (1,-1): dob('pyatno',lokmax(z*Z,pp,sg),Z,m,i=a,sg=sg,zn=z)
    return E
