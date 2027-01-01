# N335 polu335.py <zadanie.json> : dva shaga pri izvestnom periode orbity. 1) zapis' rezhetsya na kuski L, moshchnosti kuskov skladyvayutsya dlya kazhdoj orbity; 2) luchshie mesta proveryayutsya odnoj fazoj po vsej zapisi
# faza signala: 2 pi f t - z sin(W t + psi), z = 2 pi f a, X = z cos psi, Y = z sin psi, t ot voshodyashchego uzla
# polya zadaniya: imya, fajl (npy vremena), P, f1, f2, a0, a1, ps0, dfaza, L, B, R, ppor, gb, pech, sfx
import sys,os,json,time,numpy as np,cupy as cp
from scipy.stats import gamma
def setka(z0,z1,R,ps0,dps):
    dx=R*np.sqrt(3); dy=1.5*R; ny=int(z1/dy)+2; nx=int(z1/dx)+2; X=[]; Y=[]
    for j in range(-ny,ny+1):
        y=j*dy; x=(np.arange(-nx,nx+1)+.5*(j&1))*dx; q=np.hypot(x,y); k=(q>=z0-R)&(q<=z1+R)&(np.abs((np.arctan2(y,x)-ps0+np.pi)%(2*np.pi)-np.pi)<=dps+R/max(z0,1.)); X.append(x[k]); Y.append(np.full(int(k.sum()),y))
    X,Y=np.concatenate(X),np.concatenate(Y); o=np.lexsort((X//40,Y//40)); return X[o],Y[o]
KN=cp.ElementwiseKernel('int32 ia, int32 im, raw uint8 Q, raw int64 b, raw float32 w, int32 K','float32 s','s=0.f; for(int k=0;k<K;k++) s+=w[k]*(float)Q[b[(long long)ia*K+k]+im];','polu335')
class Zapis:
    def __init__(s,t,P,L,minf=150):
        s.t=t; s.P=P; s.W=2*np.pi/P; n=max(1,int(round((t[-1]-t[0])/L))); s.L=(t[-1]-t[0])/n*1.000001; i=((t-t[0])/s.L).astype(int); s.K=[t[i==j] for j in range(n)]; s.K=[k for k in s.K if len(k)>=minf]; s.n=np.array([len(k) for k in s.K],float); s.w=s.n/s.n.mean(); s.gk=s.w.sum()**2/(s.w**2).sum(); s.gt=2*(s.w**2).sum()/s.w.sum()
    def polosa(s,f1,f2,a0,a1,ps0,dps,R=2.,du=50.,dw=6.,lgp=-7.,mem=1.5e9):
        """-> (n_shablonov, M, luchshee (v,f,X,Y), spisok mest vyshe poroga); ploskost' (X,Y) rezhetsya na kletki, chtoby spektry vlezli v pamyat'"""
        W=s.W; fb=(f1+f2)/2; X0,Y0=setka(2*np.pi*f1*a0,2*np.pi*f2*a1,R,ps0,dps); um=2*np.pi*f2*a1+2*R; dm=um*W/2/np.pi; De=1/(1.2*(f2-f1+2*dm+.01)); De=max(1,int(fb*De))/fb; N=min(x*2**b for x in (1,3,5,9) for b in range(3,24) if x*2**b*De>=2*s.L); df=1/(N*De); M=int((f2-f1)/df); mg=int(dm/df)+3; Mq=M+2*mg; q0=int(np.round((f1-fb)/df)); K=len(s.K); sel=cp.asarray((np.arange(-mg,M+mg)+q0)%N); p=max(100.,np.sqrt(mem*du*dw/(K*Mq))); w_=cp.asarray((s.w/10.).astype(np.float32)); m_=cp.arange(M,dtype=cp.int32)[None]; best=(0,0,0,0); SV=[]; por=float(gamma.isf(10.**lgp,s.gk,scale=s.gt)); sr=0.; nc_=0; nt=len(X0); PR=[]
        for k,u_ in enumerate(s.K):
            tc=(u_[0]+u_[-1])/2; tau=cp.asarray(u_-tc); h=(u_[-1]-u_[0])/2; ix=((tau+h)/De).astype(cp.int32); nb=int(ix[-1])+1; ph=2*np.pi*((tau*fb)%1.); S=(cp.bincount(ix,cp.cos(ph),minlength=nb)-1j*cp.bincount(ix,cp.sin(ph),minlength=nb)).astype(cp.complex64); tb=(cp.arange(nb)+.5)*De-h; PR.append((W*tc,S,(cp.cos(W*tb)-1).astype(cp.float32)[None],(cp.sin(W*tb)-W*tb).astype(cp.float32)[None]))
        kl=(np.floor(X0/p).astype(np.int64)+10**5)*10**6+np.floor(Y0/p).astype(np.int64)+10**5; o=np.argsort(kl,kind='stable'); X0,Y0,kl=X0[o],Y0[o],kl[o]; gr=np.r_[0,np.flatnonzero(np.diff(kl))+1,nt]; JF=max(8,min(64,int(mem/(N*60))))
        for g0,g1 in zip(gr[:-1],gr[1:]):
            X,Y=X0[g0:g1],Y0[g0:g1]; B=np.empty((len(X),K),np.int64); QQ=[]; nc=0
            for k,(th,S,c1,c2) in enumerate(PR):
                u=X*np.cos(th)-Y*np.sin(th); w=X*np.sin(th)+Y*np.cos(th); iu=np.round(u/du).astype(np.int64); iw=np.round(w/dw).astype(np.int64); cod,inv=np.unique((iu+10**6)*10**7+iw+10**6,return_inverse=True); uc=((cod//10**7-10**6)*du).astype(np.float32); wc=((cod%10**7-10**6)*dw).astype(np.float32); B[:,k]=(nc+inv)*Mq+mg-np.round(u*W/2/np.pi/df).astype(np.int64); nc+=len(cod); nu=20./s.n[k]
                for a in range(0,len(cod),JF):
                    e_=min(JF,len(cod)-a); G=cp.zeros((JF,N),cp.complex64); G[:e_,:S.shape[0]]=S[None]*cp.exp(1j*(cp.asarray(wc[a:a+JF])[:,None]*c1+cp.asarray(uc[a:a+JF])[:,None]*c2)); F=cp.fft.fft(G,axis=1)[:e_][:,sel]; del G; QQ.append(cp.clip((F.real**2+F.imag**2)*np.float32(nu)+np.float32(.5),0,255).astype(cp.uint8)); del F
            Q=cp.concatenate(QQ).ravel(); del QQ; nc_+=nc; J=max(16,int(mem/(M*6)))
            for a in range(0,len(X),J):
                b=cp.asarray(B[a:a+J]); A=KN(cp.arange(len(b),dtype=cp.int32)[:,None],m_,Q,b.ravel(),w_,np.int32(K)); j=int(A.argmax()); v=float(A.ravel()[j]); sr+=float(A.sum(dtype=cp.float64))
                if v>best[0]: best=(v,f1+(j%M)*df,float(X[a+j//M]),float(Y[a+j//M]))
                g=cp.flatnonzero(A>por)
                if len(g): gg=cp.asnumpy(g); SV.append(np.c_[cp.asnumpy(A.ravel()[g]),f1+(gg%M)*df,X[a+gg//M],Y[a+gg//M]])
                del A,b
            del Q
        return dict(nt=nt,M=M,df=df,best=best,sv=np.concatenate(SV) if SV else np.zeros((0,4)),ur=sr/(nt*M)/(2*s.w.sum()),yach=nc_,N=N,kletok=len(gr)-1)
    def svyazno(s,c,R=2.2,r=.55,nf=3.,T=None,pach=8):
        """c [n,4] (v,f,X,Y) -> odna faza po vsej zapisi: luchshaya moshchnost' ryadom s kazhdym mestom: (v2,f,X,Y)"""
        t=s.t if T is None else T; W=s.W; dx,dy=setka(0,R,r,0,9.); tg=cp.asarray(t-t[0]); sn=cp.sin(W*cp.asarray(t)).astype(cp.float32); cn=cp.cos(W*cp.asarray(t)).astype(cp.float32); H=t[-1]-t[0]; NB=min(x*2**b for x in (1,3,5) for b in range(6,16) if x*2**b>=H*nf/s.L*1.6); De=H*1.000001/NB; ix=(tg/De).astype(cp.int32); NF=4*NB; dnu=1/(NF*De); kr=int(min(NB*.8/2*4, nf/2/s.L/dnu)); O=[]; kk=cp.concatenate([cp.arange(0,kr+1),cp.arange(NF-kr,NF)]); fr=np.r_[np.arange(0,kr+1),np.arange(-kr,0)]*dnu
        for v,f,x,y in c:
            ph=(2*np.pi*((tg*f)%1.)).astype(cp.float32); b=(0,f,x,y)
            for a in range(0,len(dx),pach):
                xx=cp.asarray((x+dx[a:a+pach]).astype(np.float32))[:,None]; yy=cp.asarray((y+dy[a:a+pach]).astype(np.float32))[:,None]; p=xx*sn[None]+yy*cn[None]-ph[None]; jj=(cp.arange(len(xx),dtype=cp.int32)[:,None]*NB+ix[None]).ravel(); Z=(cp.bincount(jj,cp.cos(p).ravel(),minlength=len(xx)*NB)+1j*cp.bincount(jj,cp.sin(p).ravel(),minlength=len(xx)*NB)).reshape(len(xx),NB); G=cp.fft.fft(Z,n=NF,axis=1)[:,kk]; A=(G.real**2+G.imag**2)*(2/len(t)); j=int(A.argmax()); vv=float(A.ravel()[j])
                if vv>b[0]: b=(vv,f+fr[j%len(fr)],float(xx[j//len(fr),0]),float(yy[j//len(fr),0]))
            O.append(b)
        return np.array(O).reshape(-1,4)
def prorezh(c,df,R):
    """ostavit' po odnomu mestu na gruppu (f v predelah 2 df, orbita v predelah 2R)"""
    c=c[np.argsort(-c[:,0])]; U=[]
    for q in c:
        if all(abs(q[1]-u[1])>2.5*df or np.hypot(q[2]-u[2],q[3]-u[3])>2.2*R for u in U): U.append(q)
    return np.array(U).reshape(-1,4)
if __name__=='__main__':
    Z=json.load(open(sys.argv[1])); VY='/content/orb/vy/'+Z['imya']; os.makedirs(VY,exist_ok=True); cp.fft.config.get_plan_cache().set_size(6); cp.get_default_memory_pool().set_limit(size=int(Z.get('gb',6)*2**30)); t=np.load(Z['fajl']); s=Zapis(t,Z['P'],Z.get('L',4000.)); fn=VY+'/polu'+Z.get('sfx','')+'.jsonl'; est={json.loads(l)['f1'] for l in open(fn)} if os.path.exists(fn) else set(); F=open(fn,'a'); t0=time.time(); R=Z.get('R',2.); best=[]; nsum=0.; f=Z['f1']; print('fotonov',len(t),'kuskov',len(s.K),'L',round(s.L),'eff',round(s.gk,1),flush=True); i=0
    while f<Z['f2']-1e-9:
        zz=2*np.pi*f*Z['a1']; B=min(Z.get('B',4.),max(.5,Z.get('B',4.)*(900./zz)**2*Z.get('gb',6)/6)); g=min(f+B,Z['f2']); T=time.time()
        if f not in est:
            r=s.polosa(f,g,Z['a0'],Z['a1'],Z.get('ps0',0.),Z['dfaza'],R=R,lgp=Z.get('ppor',-7.5),mem=Z.get('gb',6)*1.7e8); ntr=r['nt']*r['M']; nsum+=ntr; v=r['best']; lp=float(gamma.logsf(v[0]/r['ur'],s.gk,scale=s.gt)/np.log(10)+np.log10(ntr)); c=r['sv']; nc=len(c)
            if nc: c=prorezh(c[np.argsort(-c[:,0])][:4000],r['df'],R)[:Z.get('mest',60)]; O=s.svyazno(c); j=int(O[:,0].argmax()); o=O[j].tolist(); pp=float(c[j,0])
            else: o=[0,0,0,0]; pp=0.
            a=float(np.hypot(o[2],o[3])/2/np.pi/max(o[1],1e-9)); ps=float(np.arctan2(o[3],o[2])); rec=dict(f1=f,f2=g,nt=r['nt'],M=r['M'],lp=lp,v=v[0],vf=v[1],nad=nc,mest=len(c),svf=o,a=a,psi=ps,polu=pp,ur=r['ur'],sek=time.time()-T,yach=r['yach']); F.write(json.dumps(rec)+'\n'); F.flush(); best.append((round(o[0],1),round(o[1],5),round(a,4),round(ps,3),round(pp,1),round(lp,2)))
            if i%Z.get('pech',20)==0 or o[0]>70: print(time.strftime('%H:%M:%S'),round(f,2),round(g,2),'orbit',r['nt'],'yach',r['yach'],'summa',round(v[0],1),'lg',round(lp,2),'mest',nc,len(c),'| svyazno',best[-1],'sek',round(time.time()-T,1),'| luchshie',sorted(best,reverse=True)[:2],flush=True)
            i+=1
        f=g
    print('KONEC',sorted(best,reverse=True)[:8],'prob %.3g'%nsum,round(time.time()-t0),flush=True)
