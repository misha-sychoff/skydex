# N343 kand343.py : sobytiya na odin sezon i dol'she (sverhnovye, novye zvezdy, propazhi) po "sidam mesta"; vnutri kazhdoj yacheiki vlozheny iskusstvennye sobytiya
# python3 kand343.py <papka kubov> <papka vyhoda> [K]   - sledit za papkoj i schitaet novye yacheiki
import sys,os,json,time,glob,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'/content/ps'); import fiz343 as FZ,sid343 as SD,ekz343 as EK,ps1kub as K
dev=FZ.dev
def podg(r,var,ok,P,n=9):
    """v kazhdom pikselle: tochka + postoyannyj fon v okne n x n. potok, oshibka"""
    P=torch.as_tensor(P,dtype=torch.float32,device=dev); m=(n-P.shape[0])//2; P=F.pad(P,(m,m,m,m))[None,None] if m>0 else P[None,None]; o=torch.ones_like(P); w=torch.where(ok,1/var,0.); cv=lambda a,k:F.conv2d(a[None,None],k,padding=n//2)[0,0]
    sw=cv(w,o); swr=cv(w*r,o); wP=cv(w,P); wPP=cv(w,P*P); wPr=cv(w*r,P); det=(sw*wPP-wP**2).clamp(min=1e-30); a=(sw*wPr-wP*swr)/det; e=torch.sqrt(sw/det); nn=cv(ok.float(),o); cent=cv(ok.float(),F.pad(torch.ones(1,1,3,3,device=dev),((n-3)//2,)*4)); good=(nn>.7*n*n)&(cent>=8); return torch.where(good,a,0.),torch.where(good,e,torch.inf)
def sezony(t):
    o=np.argsort(t); sz=np.zeros(len(t),int); no=np.zeros(len(t),int); a=b=0
    for i,j in zip(o[:-1],o[1:]):
        a+=t[j]-t[i]>90; b+=t[j]-t[i]>.4; sz[j]=a; no[j]=b
    return sz,no
def navedeniya(kad):
    """nomer navedeniya: to zhe pole i tot zhe povorot = te zhe pikseli matricy. defekt matricy povtoryaetsya vnutri odnogo navedeniya, nebo net"""
    import re; D={}; o=[]
    for k in kad: m=re.search(r'ps1_\d+_\d+',k.get('reg','')); q=(m.group(0) if m else k.get('reg','')[:30],round(k.get('pa',0.))); o.append(D.setdefault(q,len(D)))
    return np.array(o)
def obrabot(nm,vyh,KK=12,nvl=30,por=7.):
    t0=time.time(); ku=FZ.Kub(nm); ku.stopki(); rng=np.random.default_rng(sum(map(ord,nm.split('/')[-1]))); D,L=EK.vlozhit(ku,rng,0,nvl,0); del ku; s=SD.Sid(nm,K=KK,dt=200.,vlozh=D); N,H,W=s.N,s.H,s.W; t=s.tt.cpu().numpy(); sz,no=sezony(t); kad=s.ku.kad; gn=navedeniya(kad); f=torch.zeros(N,H,W,dtype=torch.float16,device=dev); w=torch.zeros_like(f)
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
        for zn in (1,-1):
            m=kr((zn*S)[None,None],5,1,2)[0,0]; q=torch.nonzero((zn*S==m)&(zn*S>por)&(cn[zn]>=2)&(mn[zn]>=1)&(fl.abs()>.04*Tr7)); q=q[torch.argsort(-(zn*S)[q[:,0],q[:,1]])][:250]
            for y,x in q.tolist(): C.append((a,zn,y,x,float(S[y,x]),int(cn[zn][y,x])))
    # proverka srazu vseh: forma tochki, soglasie kadrov
    o=[]; gr=torch.arange(-5,6,device=dev); ost=[]
    for a in range(sz.max()+1):
        for zn in (1,-1):
            Q=[c for c in C if c[0]==a and c[1]==zn and 12<=c[2]<H-12 and 12<=c[3]<W-12]
            if not Q: continue
            I=torch.tensor(np.flatnonzero(sz==a),device=dev); y=torch.tensor([c[2] for c in Q],device=dev); x=torch.tensor([c[3] for c in Q],device=dev); Y=(y[:,None,None]+gr[:,None]).expand(-1,11,11); X=(x[:,None,None]+gr[None,:]).expand(-1,11,11); ii=I[:,None,None,None]
            r=torch.where(s.ok[ii,Y[None],X[None]],s.u[ii,Y[None],X[None]].float(),0.); Sg=s.S[ii,Y[None],X[None]].float()*s.g[I][:,None,None,None]; P=torch.stack([torch.tensor(FZ.psf(float(s.ku.see[i]),11),dtype=torch.float32,device=dev) for i in I.tolist()])[:,None]; am=f[I][:,y,x].float(); wy=w[I][:,y,x].float(); k=(wy>0).float(); nk=k.sum(0).clamp(min=1)
            mod=am[:,:,None,None]*P/Sg; h1=((r-mod)**2)[...,2:9,2:9].mean((2,3)); h0=(r**2)[...,2:9,2:9].mean((2,3)); nan=torch.tensor(float('nan'),device=dev); hi=torch.nanmedian(torch.where(k>0,h1,nan),0).values; hi0=torch.nanmedian(torch.where(k>0,h0,nan),0).values
            wt=k[:,:,None,None]/Sg**2; st=(r*Sg*wt).sum(0)/wt.sum(0).clamp(min=1e-20); ps=(am[:,:,None,None]*P*wt).sum(0)/wt.sum(0).clamp(min=1e-20); cc=(st*ps).sum((1,2))/torch.sqrt((st**2).sum((1,2))*(ps**2).sum((1,2))).clamp(min=1e-20); g=(zn*st).clamp(min=0)[:,2:9,2:9]; q=torch.arange(-3,4,device=dev).float(); sg=g.sum((1,2)).clamp(min=1e-9); dy=(g*q[None,:,None]).sum((1,2))/sg; dx=(g*q[None,None,:]).sum((1,2))/sg; fl=(s.ku.myag[ii,Y[None][...,4:7,4:7],X[None][...,4:7,4:7]].float().mean((2,3))/15*k).sum(0)/nk; n=k.sum(0)
            kp=(cc>.5)&(hi<2.3)&(torch.hypot(dy,dx)<1.)&(fl<.4)&(n>=4); M=torch.stack([cc,hi,hi0,dy,dx,fl,n],1).cpu().numpy()
            for j in torch.nonzero(kp)[:,0].tolist(): ost.append((Q[j],M[j]))
    for (a,zn,y,x,S,cnn),(cc,hi,hi0,dy,dx,V,nj) in ost:
        fy=f[:,y,x].float().cpu().numpy(); wy=w[:,y,x].float().cpu().numpy(); z=fy*wy; k=wy>0; J=[i for i in np.flatnonzero(sz==a) if k[i]]; nochi={}
        for i in J: nochi.setdefault(int(gn[i]),[]).append(i)
        zn_n=[float((fy[q]*wy[q]**2).sum()/np.sqrt((wy[q]**2).sum())*zn) for q in nochi.values()]; oth=[i for i in range(N) if k[i] and sz[i]!=a]; fo=(fy[oth]*wy[oth]**2).sum()/max((wy[oth]**2).sum(),1e-20) if oth else 0.; so=1/np.sqrt(max((wy[oth]**2).sum(),1e-20)) if oth else 9.; vl=[e for e in L if abs(e['y']-y)<2.5 and abs(e['x']-x)<2.5]; cv={}
        for i in J: q=cv.setdefault(kad[i]['f'],[0.,0.]); q[0]+=fy[i]*wy[i]**2; q[1]+=wy[i]**2
        gf=[]; 
        for q in nochi.values(): B_=(wy[q]**2).sum(); gf.append((float((fy[q]*wy[q]**2).sum()/B_)*zn,float(B_**-.5),len(q)))
        det=[v for v,e_,m_ in gf if v>3*e_ and v>0]; Ft=float(np.median(det)) if det else 0.; inf=[(v,e_) for v,e_,m_ in gf if e_<Ft/3.5]; dol=sum(v>.3*Ft for v,e_ in inf)/max(len(inf),1); nd=sum(v>.3*Ft for v,e_ in inf)
        x0,y0=kad[0]['crpix']; xi=-(4*x+2.5-x0)*.25/3600*np.pi/180; et=(4*y+2.5-y0)*.25/3600*np.pi/180; D0=np.radians(kad[0]['crval'][1]); rho=max(np.hypot(xi,et),1e-12); c_=np.arctan(rho); de_=np.arcsin(np.cos(c_)*np.sin(D0)+et*np.sin(c_)*np.cos(D0)/rho); ra_=kad[0]['crval'][0]+np.degrees(np.arctan2(xi*np.sin(c_),rho*np.cos(D0)*np.cos(c_)-et*np.sin(D0)*np.sin(c_)))
        o.append(dict(ra=round(float(ra_%360),6),de=round(float(np.degrees(de_)),6),dol=round(float(dol),2),nd=int(nd),ni=len(inf),F=round(Ft,2),a=a,zn=zn,cn=cnn,y=y,x=x,S=round(S,1),n=len(J),nn=len(nochi),n3=int((zn*z[J]>2).sum()),no3=int(sum(v>3 for v in zn_n)),hi=round(float(hi),2),hi0=round(float(hi0),2),cc=round(float(cc),3),dy=round(float(dy),2),dx=round(float(dx),2),fl=round(float(V),2),T=round(float(Tp[y,x]),1),Ty=round(float(Ty[y,x]),1),fo=round(float(fo),3),so=round(float(so),3),cv={b:(round(float(q[0]/q[1]),3),round(float(q[1]**-.5),3)) for b,q in cv.items()},Tb=[round(float(v),2) for v in s.T[:,y,x]],t=(round(float(t[J].min()),2),round(float(t[J].max()),2)),vl=(round(vl[0]['mag'],2),vl[0]['kl'],vl[0]['i']==a) if vl else None,lc=[(round(float(t[i]),3),kad[i]['f'],round(float(fy[i]),2),round(float(1/wy[i]),2),int(gn[i])) for i in range(N) if k[i]]))
    nl=[(round(e['mag'],2),e['kl'],e['i'],round(e['y'],1),round(e['x'],1),any(q['vl'] and abs(q['y']-e['y'])<2.5 and abs(q['x']-e['x'])<2.5 and q['a']==e['i'] and q['zn']>0 for q in o)) for e in L]; sh=[int((sz==a).sum()) for a in range(sz.max()+1)]
    json.dump(dict(nm=nm.split('/')[-1],y=s.ku.m['y'],wcs=(kad[0]['crval'],kad[0]['crpix'],kad[0]['n']),N=N,K=s.K,sez=[(round(float(t[sz==a].min()),1),round(float(t[sz==a].max()),1),sh[a]) for a in range(sz.max()+1)],C=o,L=nl,sek=round(time.time()-t0,1)),open(vyh+'.ch','w'),default=float); os.replace(vyh+'.ch',vyh); return len(C),len(o),s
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
