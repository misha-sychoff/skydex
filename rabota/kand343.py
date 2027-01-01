# N343 kand343.py : sobytiya na odin sezon i dol'she (sverhnovye, novye zvezdy, propazhi) po "sidam mesta"; vnutri kazhdoj yacheiki vlozheny iskusstvennye sobytiya
# python3 kand343.py <papka kubov> <papka vyhoda> [K]   - sledit za papkoj i schitaet novye yacheiki
import sys,os,json,time,glob,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/content/ps'); import fiz343 as FZ,sid343 as SD,ekz343 as EK,ps1kub as K
dev=FZ.dev
def podg(r,var,ok,P,n=9):
    """v kazhdom pikselle: tochka + postoyannyj fon v okne n x n. potok, oshibka"""
    P=torch.as_tensor(P,dtype=torch.float32,device=dev); m=(n-P.shape[0])//2; P=F.pad(P,(m,m,m,m))[None,None] if m>0 else P[None,None]; o=torch.ones_like(P); w=torch.where(ok,1/var,0.); cv=lambda a,k:F.conv2d(a[None,None],k,padding=n//2)[0,0]
    sw=cv(w,o); swr=cv(w*r,o); wP=cv(w,P); wPP=cv(w,P*P); wPr=cv(w*r,P); det=(sw*wPP-wP**2).clamp(min=1e-30); a=(sw*wPr-wP*swr)/det; e=torch.sqrt(sw/det); nn=cv(ok.float(),o); cent=cv(ok.float(),F.pad(torch.ones(1,1,3,3,device=dev),((n-3)//2,)*4)); good=(nn>.7*n*n)&(cent>=8); return torch.where(good,a,0.),torch.where(good,e,torch.inf)
def vlozhit2(ku,rng,nsn=70,nzv=50):
    """70 vspyshek tipa sverhnovoj (lyuboe mesto / ryadom s galaktikoj / u yarkoj zvezdy), 50 zvezd menyayut blesk na sezon ili s sezona i navsegda"""
    kad=ku.kad; H,W,N=ku.H,ku.W,ku.N; D={i:[] for i in range(N)}; L=[]; t=np.array([k['mjd'] for k in kad]); sz,no=sezony(t); gn=navedeniya(kad); m=ku.med; s0=torch.stack([1/torch.sqrt(ku.S0[c].median().clamp(min=1e-12)) for c in range(5)]); sn=(m/s0[:,None,None]).max(0).values; z=F.max_pool2d(sn[None,None],5,1,2)[0,0]; br=torch.nonzero((sn==z)&(sn>300)).cpu().numpy(); ist=torch.nonzero((sn==z)&(sn>8)&(sn<200)).cpu().numpy(); zv=torch.nonzero((sn==z)&(sn>30)&(sn<1500)).cpu().numpy(); SZ=[a for a in range(sz.max()+1) if (sz==a).sum()>=5 and len(set(gn[sz==a]))>=2]; med=m.cpu().numpy()
    if not SZ: return D,L
    def svob(y,x): return 25<y<H-25 and 25<x<W-25 and all((y-e['y'])**2+(x-e['x'])**2>22**2 for e in L)
    def dob(i,y,x,f):
        a,b=int(round(y)),int(round(x)); p=EK.zvezda(kad[i]['see'],x-b,y-a); q=f*p; n=13; k=kad[i]; q=q+rng.normal(0,1,q.shape)*np.sqrt(np.abs(q)*k['k']/max(k['gain'],.3)); D[i].append((a-6,b-6,torch.tensor(q,dtype=torch.float32,device=dev)))
    for j in range(nsn):
        kl=('lyuboe','lyuboe','u_istochnika','u_yarkoj')[j%4]
        for _ in range(60):
            if kl=='lyuboe' or (kl=='u_yarkoj' and not len(br)) or (kl=='u_istochnika' and not len(ist)): y,x=rng.uniform(26,H-26),rng.uniform(26,W-26)
            elif kl=='u_yarkoj': q=br[rng.integers(len(br))]; r,a=rng.uniform(4,12),rng.uniform(0,6.283); y,x=q[0]+r*np.sin(a),q[1]+r*np.cos(a)
            else: q=ist[rng.integers(len(ist))]; r,a=abs(rng.normal(0,1.5)),rng.uniform(0,6.283); y,x=q[0]+r*np.sin(a),q[1]+r*np.cos(a)
            if svob(y,x): break
        else: continue
        a=int(SZ[rng.integers(len(SZ))]); I=np.flatnonzero(sz==a); t0=rng.uniform(t[I].min()-10,t[I].max()-5); up=rng.uniform(8,25); dn=rng.uniform(20,120); mg=rng.uniform(18.5,23.2); cvet=rng.normal(.15,.3)
        for i in range(N):
            d=t[i]-t0; f=np.exp(-(d/up)**2) if d<0 else np.exp(-d/dn)
            if f<.02: continue
            b='grizy'.index(kad[i]['f']); dob(i,y,x,10**(.4*(23.9-mg))*f*10**(.4*cvet*(b-2)))
        L.append(dict(v='sn',kl=kl,y=y,x=x,i=a,mag=mg))
    for j in range(nzv):
        if not len(zv): break
        for _ in range(60):
            q=zv[rng.integers(len(zv))]; y,x=q[0]+rng.normal(0,.15),q[1]+rng.normal(0,.15)
            if svob(y,x): break
        else: continue
        a=int(SZ[rng.integers(len(SZ))]); nav=rng.random()<.4; I=np.flatnonzero(sz>=a if nav else sz==a); am=float(rng.choice([-1,-1,-.6,-.4,.4,.7,1.5])); pk=med[:,q[0],q[1]]/np.array([EK.zvezda(1.25,0,0)[6,6]]*5)
        for i in I: b='grizy'.index(kad[i]['f']); dob(int(i),y,x,am*max(pk[b],0.))
        L.append(dict(v='zv',kl='navsegda' if nav else 'sezon',y=y,x=x,i=a,mag=float(23.9-2.5*np.log10(max(pk.max(),.01))),am=am))
    return D,L
def sezony(t):
    o=np.argsort(t); sz=np.zeros(len(t),int); no=np.zeros(len(t),int); a=b=0
    for i,j in zip(o[:-1],o[1:]):
        a+=t[j]-t[i]>90; b+=t[j]-t[i]>.4; sz[j]=a; no[j]=b
    return sz,no
def navedeniya(kad):
    """nomer navedeniya: to zhe pole = te zhe pikseli i bliki. defekty i bliki povtoryayutsya vnutri odnogo polya (i pri povorote kamery), nebo net"""
    import re; D={}; o=[]
    for k in kad: m=re.search(r'ps1_\d+_\d+',k.get('reg','')); q=m.group(0) if m else k.get('reg','')[:30]; o.append(D.setdefault(q,len(D)))
    return np.array(o)
def shtampy(s,f,w,sz,gn,a,zn,y,x,h=10):
    """kanaly: stopka | ostatok sezona | luchshee navedenie | ostal'nye navedeniya sezona | drugie sezony | chi2 sezona | myagkie flagi"""
    N=s.N; n=len(y); g=torch.arange(-h,h+1,device=dev); Y=(y[:,None,None]+g[:,None]).clamp(0,s.H-1).expand(-1,2*h+1,2*h+1); X=(x[:,None,None]+g[None,:]).clamp(0,s.W-1).expand(-1,2*h+1,2*h+1); O=torch.zeros(n,7,2*h+1,2*h+1,device=dev); O[:,0]=torch.asinh(s.Tr[Y,X]/s.g.median()*2)/4
    def st(I):
        A=torch.zeros(n,2*h+1,2*h+1,device=dev); B=A.clone(); C=A.clone(); K_=A.clone(); M_=A.clone()
        for i in I:
            ok=s.ok[i][Y,X]; S=s.S[i][Y,X].float()*s.g[i]; u=torch.where(ok,s.u[i][Y,X].float(),0.); q=torch.where(ok,1/S**2,0.); A+=q*u*S; B+=q; C+=u.clamp(-8,8)**2; K_+=ok; M_+=s.ku.myag[i][Y,X].float()/15
        return A/torch.sqrt(B.clamp(min=1e-20)),C/K_.clamp(min=1),M_/max(len(I),1)
    I=np.flatnonzero(sz==a); S,C,M_=st(I); O[:,1]=zn*S/10; O[:,5]=C/4; O[:,6]=M_; G=sorted(set(gn[I])); V=[]
    for q in G: V.append(zn*st(I[gn[I]==q])[0])
    V=torch.stack(V); c=V[:,:,h-1:h+2,h-1:h+2].mean((2,3)); k=c.argmax(0); O[:,2]=V[k,torch.arange(n,device=dev)]/10
    V2=V.clone(); V2[k,torch.arange(n,device=dev)]=0; O[:,3]=V2.sum(0)/np.sqrt(max(len(G)-1,1))/10; J=np.flatnonzero(sz!=a); O[:,4]=zn*st(J)[0]/10 if len(J) else 0.
    return O.clamp(-4,6).half().cpu().numpy()
def obrabot(nm,vyh,KK=12,nvl=30,por=7.):
    t0=time.time(); ku=FZ.Kub(nm); ku.stopki(); rng=np.random.default_rng(sum(map(ord,nm.split('/')[-1]))); D,L=vlozhit2(ku,rng); del ku; s=SD.Sid(nm,K=KK,dt=200.,vlozh=D); N,H,W=s.N,s.H,s.W; t=s.tt.cpu().numpy(); sz,no=sezony(t); kad=s.ku.kad; gn=navedeniya(kad); f=torch.zeros(N,H,W,dtype=torch.float16,device=dev); w=torch.zeros_like(f)
    kr=F.max_pool2d
    for i in range(N):
        S=s.S[i].float()*s.g[i]; ok=s.ok[i]; ok2=ok.clone(); ok2[:4]=ok2[-4:]=False; ok2[:,:4]=ok2[:,-4:]=False; a,e=podg(torch.where(ok,s.u[i].float()*S,0.),torch.where(ok,S**2,1e12),ok2,FZ.psf(float(s.ku.see[i]))); fin=torch.isfinite(e); z=(a/e)[fin&(s.Tr<1.5*s.g.median())][::7]; c=max(float(1.4826*z.abs().median()),.9) if len(z)>1000 else 1.; f[i]=torch.where(fin,a,0.).clamp(-6e4,6e4).half(); w[i]=torch.where(fin,1/(e*c),0.).clamp(max=6e4).half()
    sr=torch.stack([1/torch.sqrt(s.ku.S0[c].median().clamp(min=1e-12)) for c in range(5)]); sn=(s.T/sr[:,None,None]).max(0).values; Tp=kr(sn[None,None],3,1,1)[0,0]; Ty=kr(sn[None,None],15,1,7)[0,0]; C=[]; BF=torch.stack([(s.b==c) for c in range(5)]).float()
    Tr7=kr(s.Tr.clamp(min=0)[None,None],7,1,3)[0,0]
    # nadezhnye nochi: predmet viden v neskol'kih kadrah nochi, a ne v odnom (chastica, sled, blik)
    for a in range(sz.max()+1):
        I=np.flatnonzero(sz==a)
        if len(I)<4: continue
        fi=f[I].float(); w2=w[I].float()**2; n=(w2>0).sum(0); ws=torch.sqrt(w2); zi=fi*ws; A=(zi.clamp(-6,6)*ws).sum(0); B=w2.sum(0); S=torch.where(n>=4,A/torch.sqrt(B.clamp(min=1e-20)),0.); fl=A/B.clamp(min=1e-20); cn={1:torch.zeros(H,W,device=dev),-1:torch.zeros(H,W,device=dev)}; nI=gn[I]
        mn={1:torch.zeros(H,W,device=dev),-1:torch.zeros(H,W,device=dev)}
        for q in np.unique(nI):
            J=np.flatnonzero(nI==q); Aj=(fi[J]*w2[J]); Bj=w2[J]; As,Bs=Aj.sum(0),Bj.sum(0); Sn=As/torch.sqrt(Bs.clamp(min=1e-20))
            for zn in (1,-1):
                if len(J)<2: cn[zn]+=(kr((zn*Sn)[None,None],3,1,1)[0,0]>4.5).float(); continue
                k=(zn*zi[J]).argmax(0,keepdim=True); A1=As-Aj.gather(0,k)[0]; B1=Bs-Bj.gather(0,k)[0]; R=torch.where(B1>0,torch.minimum(zn*Sn,zn*A1/torch.sqrt(B1.clamp(min=1e-20))*1.3),0.); R=(kr(R[None,None],3,1,1)[0,0]>2.8).float(); cn[zn]+=R; mn[zn]+=R
        for e in L:
            if not (e['i']==a or (e['v']=='zv' and e['kl']=='navsegda' and a>=e['i'])): continue
            yy,xx=int(round(e['y'])),int(round(e['x'])); ist=np.array([sum(float(p.sum()) for y0,x0,p in D[int(i)] if y0<=yy<y0+13 and x0<=xx<x0+13 and abs(y0+6-e['y'])<1.1 and abs(x0+6-e['x'])<1.1) for i in I]); wi=w[I][:,yy,xx].float().cpu().numpy(); zi_=ist*wi; zn=1 if e['v']=='sn' or e['am']>0 else -1; po={}
            for q_,z_ in zip(nI,zi_): po[int(q_)]=po.get(int(q_),0)+z_**2
            b_=S[yy-2:yy+3,xx-2:xx+3]*zn; e.setdefault('dg',[]).append((a,round(float(np.sqrt((zi_**2).sum())),1),int((np.abs(zi_)>2).sum()),sum(v>20 for v in po.values()),len(set(nI.tolist())),round(float(b_.max()),1),int(cn[zn][yy-1:yy+2,xx-1:xx+2].max()),int(mn[zn][yy-1:yy+2,xx-1:xx+2].max()),round(float((fl*zn)[yy-1:yy+2,xx-1:xx+2].max()),2),round(float(Tr7[yy,xx]),2)))
        for zn in (1,-1):
            m=kr((zn*S)[None,None],5,1,2)[0,0]; q=torch.nonzero((zn*S==m)&(zn*S>por)&(cn[zn]>=2)&(mn[zn]>=1)&(fl.abs()>.04*Tr7)); q=q[torch.argsort(-(zn*S)[q[:,0],q[:,1]])][:250]
            for y,x in q.tolist(): C.append((a,zn,y,x,float(S[y,x]),int(cn[zn][y,x])))
    # proverka srazu vseh: forma tochki, soglasie kadrov
    o=[]; gr=torch.arange(-5,6,device=dev); ost=[]; SH=[]
    for a in range(sz.max()+1):
        for zn in (1,-1):
            Q=[c for c in C if c[0]==a and c[1]==zn and 12<=c[2]<H-12 and 12<=c[3]<W-12]
            if not Q: continue
            I=torch.tensor(np.flatnonzero(sz==a),device=dev); y=torch.tensor([c[2] for c in Q],device=dev); x=torch.tensor([c[3] for c in Q],device=dev); Y=(y[:,None,None]+gr[:,None]).expand(-1,11,11); X=(x[:,None,None]+gr[None,:]).expand(-1,11,11); ii=I[:,None,None,None]
            r=torch.where(s.ok[ii,Y[None],X[None]],s.u[ii,Y[None],X[None]].float(),0.); Sg=s.S[ii,Y[None],X[None]].float()*s.g[I][:,None,None,None]; P=torch.stack([torch.tensor(FZ.psf(float(s.ku.see[i]),11),dtype=torch.float32,device=dev) for i in I.tolist()])[:,None]; am=f[I][:,y,x].float(); wy=w[I][:,y,x].float(); k=(wy>0).float(); nk=k.sum(0).clamp(min=1)
            mod=am[:,:,None,None]*P/Sg; h1=((r-mod)**2)[...,2:9,2:9].mean((2,3)); h0=(r**2)[...,2:9,2:9].mean((2,3)); nan=torch.tensor(float('nan'),device=dev); hi=torch.nanmedian(torch.where(k>0,h1,nan),0).values; hi0=torch.nanmedian(torch.where(k>0,h0,nan),0).values
            wt=k[:,:,None,None]/Sg**2; st=(r*Sg*wt).sum(0)/wt.sum(0).clamp(min=1e-20); ps=(am[:,:,None,None]*P*wt).sum(0)/wt.sum(0).clamp(min=1e-20); cc=(st*ps).sum((1,2))/torch.sqrt((st**2).sum((1,2))*(ps**2).sum((1,2))).clamp(min=1e-20); g=(zn*st).clamp(min=0)[:,2:9,2:9]; q=torch.arange(-3,4,device=dev).float(); sg=g.sum((1,2)).clamp(min=1e-9); dy=(g*q[None,:,None]).sum((1,2))/sg; dx=(g*q[None,None,:]).sum((1,2))/sg; fl=(s.ku.myag[ii,Y[None][...,4:7,4:7],X[None][...,4:7,4:7]].float().mean((2,3))/15*k).sum(0)/nk; n=k.sum(0)
            for e in L:
                for j_,c_ in enumerate(Q):
                    if abs(c_[2]-e['y'])<2.5 and abs(c_[3]-e['x'])<2.5: e.setdefault('pr',[]).append((a,zn,c_[2],c_[3],[round(float(v),2) for v in (cc[j_],hi[j_],hi0[j_],dy[j_],dx[j_],fl[j_],n[j_])]))
            kp=(cc>.5)&(hi<2.3)&(torch.hypot(dy,dx)<1.)&(fl<.4)&(n>=4); M=torch.stack([cc,hi,hi0,dy,dx,fl,n],1).cpu().numpy()
            jj=torch.nonzero(kp)[:,0]
            if len(jj): SH.append(shtampy(s,f,w,sz,gn,a,zn,y[jj],x[jj])); ost+=[(Q[j],M[j]) for j in jj.tolist()]
    for (a,zn,y,x,S,cnn),(cc,hi,hi0,dy,dx,V,nj) in ost:
        fy=f[:,y,x].float().cpu().numpy(); wy=w[:,y,x].float().cpu().numpy(); z=fy*wy; k=wy>0; J=[i for i in np.flatnonzero(sz==a) if k[i]]; nochi={}
        for i in J: nochi.setdefault(int(gn[i]),[]).append(i)
        zn_n=[float((fy[q]*wy[q]**2).sum()/np.sqrt((wy[q]**2).sum())*zn) for q in nochi.values()]; oth=[i for i in range(N) if k[i] and sz[i]!=a]; fo=(fy[oth]*wy[oth]**2).sum()/max((wy[oth]**2).sum(),1e-20) if oth else 0.; so=1/np.sqrt(max((wy[oth]**2).sum(),1e-20)) if oth else 9.; vl=[e for e in L if abs(e['y']-y)<2.5 and abs(e['x']-x)<2.5]; cv={}
        for i in J: q=cv.setdefault(kad[i]['f'],[0.,0.]); q[0]+=fy[i]*wy[i]**2; q[1]+=wy[i]**2
        gf=[]; 
        for q in nochi.values(): B_=(wy[q]**2).sum(); gf.append((float((fy[q]*wy[q]**2).sum()/B_)*zn,float(B_**-.5),len(q)))
        det=[v for v,e_,m_ in gf if v>3*e_ and v>0]; Ft=float(np.median(det)) if det else 0.; inf=[(v,e_) for v,e_,m_ in gf if e_<Ft/3.5]; dol=sum(v>.3*Ft for v,e_ in inf)/max(len(inf),1); nd=sum(v>.3*Ft for v,e_ in inf)
        x0,y0=kad[0]['crpix']; xi=-(4*x+2.5-x0)*.25/3600*np.pi/180; et=(4*y+2.5-y0)*.25/3600*np.pi/180; D0=np.radians(kad[0]['crval'][1]); rho=max(np.hypot(xi,et),1e-12); c_=np.arctan(rho); de_=np.arcsin(np.cos(c_)*np.sin(D0)+et*np.sin(c_)*np.cos(D0)/rho); ra_=kad[0]['crval'][0]+np.degrees(np.arctan2(xi*np.sin(c_),rho*np.cos(D0)*np.cos(c_)-et*np.sin(D0)*np.sin(c_)))
        o.append(dict(ra=round(float(ra_%360),6),de=round(float(np.degrees(de_)),6),dol=round(float(dol),2),nd=int(nd),ni=len(inf),F=round(Ft,2),a=a,zn=zn,cn=cnn,y=y,x=x,S=round(S,1),n=len(J),nn=len(nochi),n3=int((zn*z[J]>2).sum()),no3=int(sum(v>3 for v in zn_n)),hi=round(float(hi),2),hi0=round(float(hi0),2),cc=round(float(cc),3),dy=round(float(dy),2),dx=round(float(dx),2),fl=round(float(V),2),pik=round(float(s.Tr[y,x]/s.Tr[max(0,y-2):y+3,max(0,x-2):x+3].max().clamp(min=1e-3)),2),T=round(float(Tp[y,x]),1),Ty=round(float(Ty[y,x]),1),fo=round(float(fo),3),so=round(float(so),3),cv={b:(round(float(q[0]/q[1]),3),round(float(q[1]**-.5),3)) for b,q in cv.items()},Tb=[round(float(v),2) for v in s.T[:,y,x]],t=(round(float(t[J].min()),2),round(float(t[J].max()),2)),vl=(round(vl[0]['mag'],2),vl[0]['kl'],vl[0]['i']==a,vl[0]['v'],vl[0].get('am',1.)) if vl else None,lc=[(round(float(t[i]),3),kad[i]['f'],round(float(fy[i]),2),round(float(1/wy[i]),2),int(gn[i])) for i in range(N) if k[i]]))
    nl=[(round(e['mag'],2),e['kl'],e['i'],round(e['y'],1),round(e['x'],1),any(q['vl'] and abs(q['y']-e['y'])<2.5 and abs(q['x']-e['x'])<2.5 for q in o),e['v'],e.get('am',1.),e.get('dg'),e.get('pr')) for e in L]; sh=[int((sz==a).sum()) for a in range(sz.max()+1)]
    json.dump(dict(nm=nm.split('/')[-1],y=s.ku.m['y'],wcs=(kad[0]['crval'],kad[0]['crpix'],kad[0]['n']),N=N,K=s.K,sez=[(round(float(t[sz==a].min()),1),round(float(t[sz==a].max()),1),sh[a]) for a in range(sz.max()+1)],C=o,L=nl,sek=round(time.time()-t0,1)),open(vyh+'.ch','w'),default=float); os.replace(vyh+'.ch',vyh); np.savez_compressed(vyh.replace('.json','_sh.npz'),S=np.concatenate(SH) if SH else np.zeros((0,7,21,21),np.float16)); return len(C),len(o),s
if __name__=='__main__':
    pk,pv=sys.argv[1:3]; KK=int(sys.argv[3]) if len(sys.argv)>3 else 12; os.makedirs(pv,exist_ok=True); pust=0
    while pust<60:
        F_=[f for p in pk.split(',') for f in sorted(glob.glob(p+'/*.npz'),key=os.path.getmtime) if not os.path.exists(f"{pv}/{os.path.basename(f)[:-4]}.json")]
        if not F_: pust+=1; time.sleep(20); continue
        pust=0
        for f in F_:
            v=f"{pv}/{os.path.basename(f)[:-4]}.json"
            if os.path.exists(v): continue
            t0=time.time()
            try: a,b,s=obrabot(f,v,KK); del s; torch.cuda.empty_cache(); print(time.strftime('%H:%M:%S',time.gmtime()),os.path.basename(f),'kand',a,b,round(time.time()-t0),'s',flush=True)
            except Exception as e: print('OSHIBKA',f,repr(e)[:200],flush=True); json.dump(dict(osh=repr(e)[:200]),open(v,'w')); torch.cuda.empty_cache()
