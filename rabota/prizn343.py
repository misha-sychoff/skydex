# N343 prizn343.py : chislovye priznaki kandidatov po krivym bleska (soglasie kadrov odnoj nochi, soglasie raznyh navedenij, cveta) - dlya sud'i
import numpy as np,json,glob,os
def gruppy(mj,razr):
    o=np.argsort(mj); g=np.zeros(len(mj),int); k=0
    for a,b in zip(o[:-1],o[1:]): k+=mj[b]-mj[a]>razr; g[b]=k
    return g
def _on(k): u,i=np.unique(k,axis=0,return_inverse=True); i=np.ravel(i); O=np.zeros((len(k),len(u))); O[np.arange(len(k)),i]=1; return u,i,O
def prizn(z):
    m=json.loads(str(z['meta'])); V={k[2:]:z[k] for k in z.files if k.startswith('v_')}; n=len(V.get('y',[]))
    if not n: return m,V,np.zeros((0,1)),[]
    f=np.nan_to_num(z['LF'].astype(np.float64)); w=z['LE'].astype(np.float64); K=m['kad']; mj=np.array([k[0] for k in K]); b=np.array(['grizy'.index(k[1]) for k in K]); g=np.array([k[2] for k in K]); zn=V['zn'][:,None]; f=f*zn; ok=w>0; w2=np.where(ok,w**2,0.); s2=np.where(ok,1/np.maximum(w2,1e-20),0.); win=(mj[None]>=V['t0'][:,None]-.01)&(mj[None]<=V['t1'][:,None]+.01)&ok; W=w2*win
    bn=np.zeros(len(mj),int); en=np.zeros(len(mj),int)
    for c in range(5):
        j=np.flatnonzero(b==c)
        if len(j): bn[j]=gruppy(mj[j],.3); en[j]=gruppy(mj[j],9.)
    F=np.maximum((f*W).sum(1)/np.maximum(W.sum(1),1e-20),0); P={}
    def soglasie(kl,dol):
        """chi2 vnutri grupp; otkloneniya razresheny v dole dol ot potoka"""
        u,i,O=_on(kl); A=(f*W)@O; B=W@O; M=np.where(B>0,A/np.maximum(B,1e-20),0.); N_=(win@O); Mi=M[:,i]; v=s2+(dol*np.maximum(np.abs(Mi),F[:,None]*.5))**2; pu=np.where(win&(N_[:,i]>1),(f-Mi)/np.sqrt(np.maximum(v,1e-20)),0.); dof=np.maximum(N_-1,0).sum(1); return (pu**2).sum(1),dof,np.abs(pu).max(1),u,M,np.where(B>0,1/np.sqrt(np.maximum(B,1e-20)),np.inf),N_
    c1,d1,m1,u1,M1,E1,N1=soglasie(np.stack([b,bn],1),.1); P['cn1']=c1/np.maximum(d1,1); P['mx1']=m1; P['dof1']=d1; det=(M1>3*E1)&(N1>0); P['gr_vid']=det.sum(1); P['gr2']=(det&(N1>1)).sum(1); inf=(E1<F[:,None]/3.)&(N1>0); P['gr_inf']=inf.sum(1); P['gr_dol']=(inf&(M1>.3*F[:,None])).sum(1)/np.maximum(inf.sum(1),1)
    for c in range(5): P[f'pol{c}']=((u1[:,0]==c)[None]&det).sum(1)
    P['npol']=sum((P[f'pol{c}']>0).astype(int) for c in range(5)); c2,d2,m2,u2,M2,E2,N2=soglasie(np.stack([b,en],1),.3); P['cn2']=c2/np.maximum(d2,1); P['mx2']=m2
    # raznye navedeniya v odnoj polose i v odin srok (9 sut)
    u3,i3,O3=_on(np.stack([b,en,g],1)); A=(f*W)@O3; B=W@O3; M3=np.where(B>0,A/np.maximum(B,1e-20),np.nan); E3=np.where(B>0,1/np.maximum(B,1e-20),np.inf); ng=np.zeros(n); dr=np.zeros(n); sp=np.zeros(n); 
    for q in np.unique(u3[:,:2],axis=0):
        j=np.flatnonzero((u3[:,:2]==q).all(1))
        if len(j)<2: continue
        a=M3[:,j]; e=E3[:,j]; kk=np.isfinite(a)&(e<(F[:,None]/2.5)**2); a_=np.where(kk,a,np.nan)
        with np.errstate(all='ignore'):
            mx=np.nanmax(np.where(kk,a,-np.inf),1); mn=np.nanmin(np.where(kk,a,np.inf),1); two=kk.sum(1)>1; ev=np.where(kk,e,0).sum(1); d=np.where(two,(mx-mn)/np.sqrt(ev+(.25*np.maximum(mx,F))**2),0.)
        ng+=two; dr=np.maximum(dr,d); sp+=two&(mn>.45*mx)
    P['nav_par']=ng; P['nav_razn']=dr; P['nav_sogl']=sp
    ut,it,Ot=_on(g[:,None]); A=(f*W)@Ot; B=W@Ot; S_=np.where(B>0,A/np.sqrt(np.maximum(B,1e-20)),0.); P['nav_vid']=(S_>4).sum(1); P['nav_max']=S_.max(1)/np.maximum(np.sqrt((S_**2).sum(1)),1e-9); noch=gruppy(mj,.4); un,i_,On=_on(noch[:,None]); S2=np.where(W@On>0,((f*W)@On)/np.sqrt(np.maximum(W@On,1e-20)),0.); P['noch_vid']=(S2>3).sum(1); P['noch']=((win@On)>0).sum(1)
    # te zhe pikseli matricy v drugoe vremya: defekt tam byl by vsegda, nebesnoe sobytie net
    vid=(S_>4)[:,it]; est=ok&(s2<(F[:,None]/3.5)**2); pust=est&vid&(f<.3*F[:,None]); P['nav_pust']=pust.sum(1); P['nav_pustg']=((pust@On)>0).sum(1); P['vid_kadr']=(est&(f>.5*F[:,None])).sum(1)
    vn=ok&~win; B0=(w2*vn).sum(1); f0=(f*w2*vn).sum(1)/np.maximum(B0,1e-20); P['vne_sig']=f0*np.sqrt(B0); P['vne_dol']=f0/np.maximum(F,1e-6); pv=np.where(vn,f*w,0.); P['vne_mx']=pv.max(1); P['vne_mn']=pv.min(1); P['vne_rms']=np.sqrt((np.clip(pv,-20,20)**2).sum(1)/np.maximum(vn.sum(1),1))
    for c in range(5): j=(b==c)[None]; B_=(W*j).sum(1); P[f'F{c}']=np.where(B_>0,(f*W*j).sum(1)/np.maximum(B_,1e-20)/np.maximum(F,1e-6),0.).clip(-5,9); P[f'sF{c}']=np.where(B_>0,1/np.sqrt(np.maximum(B_,1e-20))/np.maximum(F,1e-6),9.).clip(0,9)
    for k in ('S','cn','mn','ni','nd','z3','cc','hi','hi0','dy','dx','fl','n','T','Ty','pik'): P['v_'+k]=V[k]
    P['F']=F; P['dolg']=V['t1']-V['t0']; Tb=V['Tb']; s5=np.maximum(Tb,1e-3); P['otn']=F/np.maximum(Tb.max(1),F*.05); P['hi_ot']=V['hi0']/np.maximum(V['hi'],.1); im=sorted(P); return m,V,np.stack([np.asarray(P[k],float) for k in im],1),im
