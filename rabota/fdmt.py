# N294: bystraya dedispersiya (FDMT, Zackay i Ofek 2017) na videokarte. S[dt,t]: summa vdol' krivoj zaderzhki, t - prihod na NIZHNEM krae polosy
import numpy as np, torch
K=4.148808  # ms GGc^2 / (pk/sm3)
class FDMT:
    def __init__(s,fc,df,D,dev='cuda',D0=0):
        """fc - centry kanalov po vozrastaniyu, GGc (podryad, bez dyr); df - shirina kanala, GGc; D - najbol'shaya zaderzhka cherez vsyu polosu, otschyoty; nuzhny stroki D0..D"""
        s.D,s.D0,s.dev=D,D0,dev; n=len(fc); g=lambda f: f**-2.; lo=fc-df/2; hi=fc+df/2; s.G=g(lo[0])-g(hi[-1]); dt=lambda a,c: int(np.ceil(D*(g(a)-g(c))/s.G-1e-9))
        sub=[(lo[i],hi[i],dt(lo[i],hi[i])) for i in range(n)]; init=[]; row=0; st=[]
        for i,(a,c,m) in enumerate(sub): st.append(row); init+=[(i,k) for k in range(m+1)]; row+=m+1
        lev=[]
        while len(sub)>1:
            nsub=[]; nst=[]; L=[]; U=[]; Sh=[]; row=0
            for j in range(0,len(sub),2):
                nst.append(row)
                if j+1==len(sub): a,c,m=sub[j]; L+=[st[j]+k for k in range(m+1)]; U+=[-1]*(m+1); Sh+=[0]*(m+1); nsub.append((a,c,m)); row+=m+1; continue
                (a,b,m1),(b2,c,m2)=sub[j],sub[j+1]; m=dt(a,c); k=np.arange(m+1); r=(g(a)-g(b2))/(g(a)-g(c)); d1=np.minimum(np.rint(k*r).astype(int),m1); d2=np.minimum(k-d1,m2); L+=(st[j]+d1).tolist(); U+=(st[j+1]+d2).tolist(); Sh+=d1.tolist(); nsub.append((a,c,m)); row+=m+1
            lev.append([np.array(L),np.array(U),np.array(Sh),row]); sub,st=nsub,nst
        # obrezka nenuzhnyh strok sverhu vniz
        nado=np.arange(D0,D+1); NA=[]
        for l in range(len(lev)-1,-1,-1):
            L,U,Sh,row=lev[l]; L,U,Sh=L[nado],U[nado],Sh[nado]; q=np.unique(np.r_[L,U[U>=0]]); nov=np.full(q.max()+1,-1); nov[q]=np.arange(len(q)); lev[l]=(nov[L],np.where(U>=0,nov[np.maximum(U,0)],-1),Sh,len(nado)); nado=q
        init=[init[k] for k in nado]; s.ch=torch.tensor([q[0] for q in init],device=dev); s.kk=torch.tensor([q[1] for q in init],device=dev); s.ni=len(init)
        s.lev=[(torch.tensor(L,device=dev),torch.tensor(np.maximum(U,0),device=dev),torch.tensor(Sh,device=dev),torch.tensor((U>=0).astype(np.float32),device=dev)[:,None],bool((U<0).any()),row) for L,U,Sh,row in lev]
    def dm(s,ts): return np.arange(s.D0,s.D+1)*ts/(K*s.G)
    def __call__(s,x,kusok=400):
        """x: kanaly x vremya; -> S[D0..D, T]; pervye D otschyotov negodny (net dannyh do nachala)"""
        T=x.shape[1]; z=torch.zeros(T,dtype=x.dtype,device=x.device); m=int(s.kk.max()); cur=x[s.ch]
        for q in range(1,m+1): w=(s.kk>=q); cur[w,q:]+=x[s.ch[w],:T-q]
        for L,U,Sh,mk,neck,row in s.lev:
            fl=torch.cat([z,cur.reshape(-1)]); vw=fl.unfold(0,T,1); out=torch.empty(row,T,dtype=x.dtype,device=x.device)
            for a in range(0,row,kusok):
                b=min(row,a+kusok); y=vw[U[a:b]*T-Sh[a:b]+T]
                if neck: y=y*mk[a:b].to(y.dtype)
                out[a:b]=cur[L[a:b]]+y
            cur=out; del fl,vw
        return cur
