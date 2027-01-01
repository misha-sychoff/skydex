# N334 prolet334.py <zadanie.json> : polukogerentnaya summa po proletam (kusok << orbity). orbita: P i serediny zatmenij po epoham; f i a neizvestny, sdvig dt po setke
# faza signala 2 pi f (t - a sin(W t)), t ot voshodyashchego uzla; vnutri kuska linejnaya chast' orbity = sdvig chastoty f(1-a W cos th), ostal'noe snimaetsya na gruboj setke a
import sys,os,glob,json,time,numpy as np
sys.path.insert(0,'/content/orb')
from scipy.stats import gamma
def chit(f,kan=None):
    z=np.load(f); t,p,g=z['t'],z['p'],z['g']; G=256 if p.max()>63 else 64 if p.max()>31 else 32 if p.max()>15 else 16; l=(kan or {'256':45,'64':24,'32':12,'16':8})[str(G)]
    if p.max()==0: return t,g
    return t[p<=l],g
def kuski(Z):
    import exo332 as E
    P=Z['P']; K=[]; REF=Z['ref']
    for f in sorted(glob.glob(Z['dir']+'/*.npz')):
        t,g=chit(f,Z.get('kan')); mj=t[0]/86400+REF
        if len(t)<Z.get('minf',2000) or not Z.get('m0',0)<mj<Z.get('m1',1e9): continue
        if Z.get('vspl',True): t,nv=E.vspl(t)
        if len(t)<Z.get('minf',2000): continue
        n=np.round((t.mean()-Z['Tzat'])/P); u=t-(Z['Tzat']+n*P-P/4); fz=(u/P)%1.
        if Z.get('dl'): u=u[abs((fz-.25+.5)%1-.5)*P>Z['dl']/2+12]
        if len(u)<Z.get('minf',2000): continue
        L=Z['L']; c=np.r_[0,np.flatnonzero(np.diff(u)>60)+1,len(u)]
        for a,b in zip(c[:-1],c[1:]):
            m=max(1,int(np.ceil((u[b-1]-u[a])/L))); kr=np.searchsorted(u[a:b],u[a]+(u[b-1]-u[a]+1e-6)*np.arange(1,m)/m)+a; kr=np.r_[a,kr,b]
            for x,y in zip(kr[:-1],kr[1:]):
                if y-x>=Z.get('minf',2000) and u[y-1]-u[x]>100 and (y-x)/(u[y-1]-u[x])>Z.get('minr',0): K.append((mj,u[x:y]))
    return K
KN="""int jq=ji[ia]; float fm=f1+im*df; float fl=(f1-fb)+im*df-a[ia]*Oc*fm; int q=(int)floorf(fl/df+.5f); if(q<0) q+=N; A=A0+w*Q[jq*N+q];"""
class Poisk:
    def __init__(s,K,P,L,a0,a1,wes=None,mem=None):
        import cupy as cp; s.cp=cp; s.K=K; s.P=P; s.W0=2*np.pi/P; s.L=L; s.a0=a0; s.a1=a1; s.n=np.array([len(k[1]) for k in K],float); s.w=s.n/s.n.mean() if wes is None else wes
        s.kn=cp.ElementwiseKernel('int32 ia, int32 im, raw float32 Q, raw int32 ji, raw float32 a, float32 f1, float32 fb, float32 df, float32 Oc, float32 w, int32 N, float32 A0','float32 A',KN,'pr334')
        k_=s.w.sum()**2/(s.w**2).sum(); s.gk=k_; s.gt=2*(s.w**2).sum()/s.w.sum()
    def lp(s,v): return float(gamma.logsf(v,s.gk,scale=s.gt)/np.log(10))
    def polosa(s,f1,f2,dt=0.,vernut=False):
        cp=s.cp; W=s.W0; fb=(f1+f2)/2; sm=f2*s.a1*W; De=1/(1.2*((f2-f1)+2*sm+.2)); De=max(1,int(fb*De))/fb; Lp=2*s.L; N=min(x*2**b for x in (1,3,5,9) for b in range(4,24) if x*2**b*De>=Lp); df=1/(N*De); x=W*s.L/2; da=.7/(2*np.pi*f2*(1-np.cos(min(x,1.5)))); J=max(1,int(np.ceil((s.a1-s.a0)/da))); ac=s.a0+(np.arange(J)+.5)*(s.a1-s.a0)/J; daf=.5*df/(f2*W); I=max(1,int(np.ceil((s.a1-s.a0)/daf))); af=s.a0+(np.arange(I)+.5)*(s.a1-s.a0)/I; ji=np.minimum(((af-s.a0)/((s.a1-s.a0)/J)).astype(int),J-1); M=int((f2-f1)/df)
        Jc=max(1,int(4e6//N)); A=cp.zeros((I,M),cp.float32); i_=cp.arange(I,dtype=cp.int32)[:,None]; m_=cp.arange(M,dtype=cp.int32)[None]; jj=cp.asarray(ji.astype(np.int32)); aa=cp.asarray(af.astype(np.float32)); acg=cp.asarray(ac)[:,None]; V=[]
        for (mj,u),w in zip(s.K,s.w):
            tc=(u[0]+u[-1])/2; tau=cp.asarray(u-tc); ix=((tau+cp.float64(u[-1]-u[0])/2)/De).astype(cp.int32); nb=int(ix[-1])+1; ph=2*np.pi*((tau*fb)%1.); S=(cp.bincount(ix,cp.cos(ph),minlength=nb)-1j*cp.bincount(ix,cp.sin(ph),minlength=nb)).astype(cp.complex64); tb=(cp.arange(nb)+.5)*De-(u[-1]-u[0])/2; th=W*(tc-dt); g=cp.sin(th+W*tb)-np.sin(th)-np.cos(th)*W*tb
            for c0 in range(0,J,Jc):
                c1=min(J,c0+Jc); i0,i1=np.searchsorted(ji,[c0,c1]); 
                if i1<=i0: continue
                F=cp.fft.fft(S[None]*cp.exp(2j*np.pi*fb*acg[c0:c1]*g[None]).astype(cp.complex64),n=N,axis=1); Q=((F.real**2+F.imag**2)*(2/len(u))).astype(cp.float32); del F
                s.kn(i_[:i1-i0],m_,Q.ravel(),jj[i0:i1]-c0,aa[i0:i1],np.float32(f1),np.float32(fb),np.float32(df),np.float32(W*np.cos(th)),np.float32(w),np.int32(N),A[i0:i1],A[i0:i1]); del Q
            del S,g,tau,ix,ph
        ur=float(A.mean())/(2*s.w.sum()); j=int(A.argmax()); v=float(A.ravel()[j])/ur; r=dict(f1=f1,f2=f2,dt=dt,v=v,f=f1+(j%M)*df,a=float(af[j//M]),ntr=I*M,ur=ur,df=df,I=I,J=J,N=N,lp=s.lp(v)+np.log10(I*M)); 
        if vernut: return r,A,af,f1+np.arange(M)*df
        return r
    def po_kuskam(s,f,a,dt=0.):
        W=s.W0; R=[]
        for (mj,u),w in zip(s.K,s.w):
            q=(f*(u-a*np.sin(W*(u-dt))))%1.; z=np.exp(2j*np.pi*q).sum(); R.append((mj,len(u),2*abs(z)**2/len(u),float(np.angle(z)/2/np.pi%1),u[0]))
        return R
if __name__=='__main__':
    Z=json.load(open(sys.argv[1])); VY='/content/orb/vy/'+Z['imya']; os.makedirs(VY,exist_ok=True); import cupy as cp; cp.fft.config.get_plan_cache().set_size(4); cp.get_default_memory_pool().set_limit(size=int(Z.get('gb',2.2)*2**30)); t0=time.time()
    K=kuski(Z); nk=np.array([len(k[1]) for k in K],float); rk=nk/np.array([k[1][-1]-k[1][0] for k in K]); wk=nk*np.clip(1-Z.get('fon',0.)/rk,0,1)**2; wk/=wk.mean(); X=Poisk(K,Z['P'],Z['L'],Z['a0'],Z['a1'],wes=wk); print('kuskov',len(K),'mln',round(X.n.sum()/1e6,2),'eff',round(X.gk,1),'sek',round(time.time()-t0),flush=True); F=open(VY+'/prolet'+Z.get('sfx','')+'.jsonl','a'); best=[]; f=Z['f1']; nt=0; DT=np.arange(-Z.get('dts',0),Z.get('dts',0)+.1,Z.get('dth',1e9)) if Z.get('dts') else [0.]
    while f<Z['f2']-1e-9:
        f2=min(f+Z.get('B',8.),Z['f2']); T=time.time(); R=[X.polosa(f,f2,float(d)) for d in DT]; r=min(R,key=lambda q:q['lp']); r['lp']+=np.log10(len(DT)); r['ntr']*=len(DT); nt+=r['ntr']; F.write(json.dumps(r)+'\n'); F.flush(); best.append((round(r['lp'],2),round(r['f'],5),round(r['a'],4),round(r['dt'],1),round(r['v'],1)))
        if int(round(f-Z['f1']))%int(Z.get('pech',80))==0 or r['lp']<-1.5: print(time.strftime('%H:%M:%S'),f,f2,best[-1],'ur',round(r['ur'],3),'I J N',r['I'],r['J'],r['N'],'sek',round(time.time()-T,1),'| luchshie',sorted(best)[:3],flush=True)
        f=f2
    print('KONEC',sorted(best)[:8],'ntr',f'{nt:.3g}',round(time.time()-t0),flush=True)
