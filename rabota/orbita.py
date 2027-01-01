# N321 orbita.py : polukogerentnyj poisk volchkov na krugovoj orbite po VSEM chastotam srazu (cupy), dalee dlina svyaznogo kuska rastet do vsego nablyudeniya (numba)
import numpy as np,time
from numba import njit,prange
from scipy.optimize import minimize
FS=4096; FLO=60.; FHI=1200.; VM=1e-4
SRC=r'''
#define WG 256
#define PD 14
#define WD (WG+2*PD)
#define RR 40
extern "C" __global__ void chast(const float* __restrict__ P,const int* __restrict__ sh,const int NF,const int nt,const int j0,const int nj,float* __restrict__ acc){
 __shared__ float L[RR*WD]; const int b=blockIdx.x*WG,x=threadIdx.x;
 for(int e=x;e<RR*WD;e+=WG){ const int r=e/WD,c=e-r*WD; L[e]=P[(size_t)r*NF+j0+b-PD+c]; }
 __syncthreads();
 const int i=b+x; if(i>=nj) return; const float* p0=L+PD+x; const int* s=sh; float* a=acc+i;
 for(int t=0;t<nt;t++){ float q=0.f; const float* p=p0;
#pragma unroll
  for(int k=0;k<RR/4;k++){ const int w=s[k]; q+=p[(int)(signed char)(w)]; q+=p[WD+(int)(signed char)(w>>8)]; q+=p[2*WD+(int)(signed char)(w>>16)]; q+=p[3*WD+(w>>24)]; p+=4*WD; }
  *a+=q; a+=nj; s+=RR/4; }
}
extern "C" __global__ void luchshe(const float* __restrict__ acc,const int nt,const int nj,const int j0,const int t0,float* best,int* arg){
 const int i=blockIdx.x*WG+threadIdx.x; if(i>=nj) return; float b=best[j0+i]; int a=arg[j0+i]; const float* c=acc+i;
 for(int t=0;t<nt;t++){ const float q=*c; c+=nj; if(q>b){b=q;a=t0+t;} }
 best[j0+i]=b; arg[j0+i]=a; }
'''
_K=None
def yadro():
    global _K
    if _K is None:
        import cupy as cp; m=cp.RawModule(code=SRC,options=('-use_fast_math',)); _K=(m.get_function('chast'),m.get_function('luchshe'))
    return _K
def slozhit(P,M,NF,sh,j0,nj,t0,best,arg,acc):
    """sh: cupy int8 (nt,MR) , MR kratno 40"""
    import cupy as cp
    k1,k2=yadro(); nt,MR=sh.shape; A=acc[:nt*nj]; A[:]=0; g=((nj+255)//256,)
    for c in range(0,MR,40): k1(g,(256,),(P[c:],cp.ascontiguousarray(sh[:,c:c+40]).view(cp.int32).ravel(),NF,nt,j0,nj,A))
    k2(g,(256,),(A,nt,nj,j0,t0,best,arg))
def kuski(t,T,dolya=.5,mn=100):
    """t otsortirovano, s -> [(i0,i1,a0)] kuski po T ot nachala kazhdogo nepreryvnogo uchastka"""
    L=[]; g=np.flatnonzero(np.diff(t)>min(T*.25,30.)); b=np.r_[t[0],t[g+1]]; e=np.r_[t[g],t[-1]]
    for x,y in zip(b,e):
        n=max(1,int(np.floor((y-x)/T+1-dolya)))
        for j in range(n):
            a0=x+j*T; i0,i1=np.searchsorted(t,[a0,min(a0+T,y+1e-6)])
            if i1-i0>=mn and t[i1-1]-t[i0]>dolya*T*.8: L.append((i0,i1,a0))
    return L
def spektry(t,T,maska=None,fon_hz=3.):
    """-> P (M,NF+2*PAD) float32 cupy: (moshchnost'/fon-1)*2*ves, vesa, centry kuskov, f0, df, pad"""
    import cupy as cp
    from scipy.ndimage import median_filter
    L=kuski(t,T); M=len(L)
    if M<3: return None
    N=FS*T*2; df=1./(2*T); lo=int(FLO/df); hi=int(FHI/df); pad=32; MR=-(-M//40)*40; P=cp.zeros((MR,hi-lo+2*pad),cp.float32); n=np.array([i1-i0 for i0,i1,_ in L],float); w=n/n.mean(); c=np.array([a0+T/2. for _,_,a0 in L])
    for k,(i0,i1,a0) in enumerate(L):
        ix=cp.asarray(((t[i0:i1]-a0)*FS).astype(np.int32)); v=cp.bincount(ix,minlength=N)[:N].astype(cp.float32); A=cp.fft.rfft(v)[lo-pad:hi+pad]; P[k]=(A.real**2+A.imag**2)*(2./(i1-i0)); del v,A
    Q=P[:M]; m=(Q*cp.asarray(w,cp.float32)[:,None]).sum(0)/w.sum(); b=max(1,int(.25/df)); q=m[:len(m)//b*b].reshape(-1,b); q=cp.median(q,1)/.6931*1. if False else q.mean(1); q=cp.asnumpy(q); f_=median_filter(q,2*int(fon_hz/.25/2)+1,mode='nearest'); F=np.interp(np.arange(len(m)),(np.arange(len(q))+.5)*b,f_); Q/=cp.asarray(F,cp.float32)[None]; Q-=1.; Q*=2.
    if maska is not None:
        fr=(np.arange(lo-pad,hi+pad))*df; g=cp.asarray(maska(fr)); Q[:,g]=0
    # odinochnye ogromnye vybrosy (sryvy chasov, pomekhi) ogranichit'
    cp.minimum(Q,60.,out=Q); Q*=cp.asarray(w,cp.float32)[:,None]
    return P,w,c,lo*df,df,pad
def setka(T,c,JT,Pmin=600.,Pmax=86400.,kv=1.5):
    """orbity: [(K,[Omega],nphi)]"""
    span=max(c[-1]-c[0]+T,T*3.); O=[]
    for j in range(1,JT+1):
        K=j*.5/T; w1=min(2*np.pi/Pmin,kv/(K*T*T)); w0=2*np.pi/min(Pmax,max(4*span,3600.)); dw=1./(T*K*span); W=np.arange(w0,max(w1,w0+dw*.5),dw); O.append((K,W,max(8,int(np.ceil(2*np.pi*K*T/.5)))))
    return O,span
def poisk(t,T,JT,maska=None,nt=256,top=40,razn=.25,peremesh=None):
    import cupy as cp
    R=spektry(t,T,maska)
    if R is None: return None
    P,w,c,f0,df,pad=R; MR,NF=P.shape; M=len(w); nj=NF-2*pad; best=cp.full(NF,-1e9,cp.float32); arg=cp.full(NF,-1,cp.int32); cc=c.copy(); acc=cp.zeros(nt*nj,cp.float32)
    if peremesh is not None: cc=c[np.random.default_rng(peremesh).permutation(M)]
    u=cp.asarray(np.r_[cc-cc.mean(),np.zeros(MR-M)],cp.float32); O,span=setka(T,np.sort(cc),JT); tab=[(0.,0.,0.)]; n=1; sh=cp.zeros((1,MR),cp.int8); slozhit(P,M,NF,sh,pad,nj,0,best,arg,acc); raw=best.copy(); ops=0
    for K,W,nf in O:
        j1=max(0,int((K/VM-f0)/df))
        if j1>=nj: break
        ph=np.arange(nf)*2*np.pi/nf; G=np.stack(np.meshgrid(W,ph,indexing='ij'),-1).reshape(-1,2)
        for a in range(0,len(G),nt):
            g=G[a:a+nt]; s=cp.rint(2*T*K*cp.cos(cp.asarray(g[:,0],cp.float32)[:,None]*u[None]+cp.asarray(g[:,1],cp.float32)[:,None])).astype(cp.int8); slozhit(P,M,NF,s,pad+j1,nj-j1,n,best,arg,acc); tab+=[(K,x,y) for x,y in g]; n+=len(g); ops+=len(g)*M*(nj-j1)
        cp.cuda.Stream.null.synchronize()
    sg=2*np.sqrt((w**2).sum()); z=cp.asnumpy(best[pad:pad+nj])/sg; ar=cp.asnumpy(arg[pad:pad+nj]); z0=cp.asnumpy(raw[pad:pad+nj])/sg; fr=f0+np.arange(nj)*df; D=[]; zz=z.copy(); r=int(razn/df)
    for _ in range(top):
        i=int(zz.argmax())
        if zz[i]<=0: break
        K,W,ph=tab[ar[i]]; D.append(dict(T=T,z=round(float(z[i]),2),f=float(fr[i]),K=K,P=(2*np.pi/W if W else 0.),ph=float(ph),z0=round(float(z0[max(0,i-r):i+r+1].max()),2))); zz[max(0,i-r):i+r+1]=-9
    del P,best,arg,raw,acc
    return D,dict(T=T,M=M,nt=n,nj=nj,tm=float(cc.mean()),span=span,ops=ops,ws=float((w**2).sum()/w.sum()**2*M))
# ------------------------------------------------ svyaznoj doschet
def szhat(t,fr,dt):
    """sobytiya -> kompleksnye summy na otrezkah dt pri chastote fr: (c,s,n,vremya centra)"""
    k=((t-t[0])/dt).astype(np.int64); u,i=np.unique(k,return_inverse=True); x=fr*t; x-=np.floor(x); x*=2*np.pi; c=np.bincount(i,np.cos(x)); s=np.bincount(i,np.sin(x)); n=np.bincount(i).astype(float); return c,s,n,np.bincount(i,t)/n
@njit(fastmath=True,cache=False)
def sv(c,s,n,t,gr,ng,fr,f,A,W,Ta,tc):
    C=np.zeros(ng); S=np.zeros(ng); N=np.zeros(ng)
    for i in range(len(t)):
        g=f*(t[i]-A*np.sin(W*(t[i]-Ta))-tc)-fr*t[i]; g=(g-np.floor(g))*2*np.pi; x=np.cos(g); y=np.sin(g); k=gr[i]; C[k]+=c[i]*x-s[i]*y; S[k]+=s[i]*x+c[i]*y; N[k]+=n[i]
    o=0.; q=0.; m=0
    for k in range(ng):
        if N[k]>30: o+=2*(C[k]**2+S[k]**2)/N[k]-2; m+=1
    return o,m
def doschet(t,d,tm,it=220,Lm=(1,2,4,8,16,32,64,128,256,512)):
    """d iz poisk -> rost: [(L,M,summa-2M,z)], Z2, parametry (f,A,P,Ta)"""
    T=d['T']; span=t[-1]-t[0]; tc=(t[0]+t[-1])/2; f=d['f']; W=2*np.pi/d['P'] if d['P'] else 2*np.pi/20000.; K=max(d['K'],.1/T); A=K/(f*W); Ta=tm-(d['ph']+np.pi)/W; dt=min(8.,.06/(K+.5/T)); C,S,N,tt=szhat(t,f,dt); p=np.array([f,A,W,Ta]); R=[]
    for m in Lm:
        L=min(T*m,span*1.01); gr=((tt-t[0])/L).astype(np.int64); u,gr=np.unique(gr,return_inverse=True); ng=len(u); Le=min(L,np.pi/p[2]); Kt=max(p[0]*p[1]*p[2],.05/L); st=np.array([.3/L,.2/(Le*p[0]*p[2]),.3/(Le*Kt*span),.15/(Le*Kt*p[2])]); g=lambda q:-sv(C,S,N,tt,gr,ng,d['f'],p[0]+q[0]*st[0],abs(p[1]+q[1]*st[1]),p[2]+q[2]*st[2],p[3]+q[3]*st[3],tc)[0]; b=None
        for s in ((0,0,0,0),(.7,0,0,0),(-.7,0,0,0)):
            s=np.array(s,float); r=minimize(g,s,method='Nelder-Mead',options=dict(maxiter=it,xatol=2e-3,fatol=2e-3,initial_simplex=np.vstack([s]+[s+.8*np.eye(4)[i] for i in range(4)])))
            if b is None or r.fun<b.fun: b=r
        p=np.array([p[0]+b.x[0]*st[0],abs(p[1]+b.x[1]*st[1]),p[2]+b.x[2]*st[2],p[3]+b.x[3]*st[3]]); o,mm=sv(C,S,N,tt,gr,ng,d['f'],*p,tc); R.append((round(L),mm,round(o,1),round(o/(2*np.sqrt(max(mm,1))),2)))
        if L>=span: break
    return R,round(R[-1][2]+2,1),dict(f=float(p[0]),A=float(p[1]),P=float(2*np.pi/p[2]),Ta=float(p[3]),tc=float(tc))
def vse(t,maska=None,plan=((512,10),(256,12),(128,12)),ntop=12,nt=256,top=40,peremesh=None,dos=True):
    D=[]; I=[]; t0=time.time()
    for T,J in plan:
        r=poisk(t,T,J,maska,nt,top,peremesh=peremesh)
        if r is None: continue
        for d in r[0]: d['tm']=r[1]['tm']
        D+=r[0]; I.append(dict(r[1],sek=round(time.time()-t0,1))); t0=time.time()
    # poryadok: po veroyatnosti s uchetom chisla shablonov (priblizhenno: gamma-hvost)
    from scipy.stats import gamma
    for d in D:
        i=[x for x in I if x['T']==d['T']][0]; m=i['M']/max(i['ws'],1e-9); d['lg']=round(float(gamma.logsf(m+d['z']*np.sqrt(m),m)/np.log(10)+np.log10(i['nt']*i['nj']*.3)),1)
    D.sort(key=lambda d:d['lg']); U=[]
    for d in D:
        if all(abs(d['f']-u['f'])>.1 for u in U): U.append(d)
    if dos:
        for d in U[:ntop]:
            try: R,Z,p=doschet(t,d,d['tm']); d.update(rost=R,Z=Z,p=p)
            except Exception as e: d['er']=repr(e)[:80]
    return U,I
