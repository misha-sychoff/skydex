# N332 exo332.py : EXO 0748-676, RXTE. Orbita iz zatmenij (+-2 s), kanaly do ~20 keV, vspleski i zatmeniya vyrezany; 1) kazhdyj seans otdel'no, 2) summa vseh seansov i po godam
import sys,os,glob,json,time,numpy as np,pandas as pd
sys.path.insert(0,'/content/orb'); REFM=49353.000696574074; Pe=.159337819*86400; F0=.7625; DIR='/content/orb/rxf/exo'; VY='/content/orb/vy/exo'
def chit(f):
    z=np.load(f); t,p,g=z['t'],z['p'],z['g']; G=256 if p.max()>63 else 64 if p.max()>31 else 32 if p.max()>15 else 16; k=p<={256:45,64:24,32:12,16:8}[G]; return t[k],g
def vspl(t):
    s=np.floor(t-t[0]).astype(np.int64); u,inv,c=np.unique(s,return_inverse=True,return_counts=True); ser=pd.Series(c,dtype=float).rolling(121,center=True,min_periods=10).median().values; pl=c>np.maximum(1.6*ser,ser+8*np.sqrt(ser+2)); q=pl.copy(); q[1:]|=pl[:-1]; q[:-1]|=pl[1:]
    for k in range(1,len(q)): q[k]|=(c[k]>1.3*ser[k]+2*np.sqrt(ser[k])) and q[k-1]
    return t[~q[inv]],int(q.sum())
def seredina(t_,g,P,f0,dl=498.,pol=900.,sh=2.):
    O=[]
    for m in range(int(np.ceil(t_[0]/P-f0-.06)),int(np.floor(t_[-1]/P-f0+.06))+1):
        c0=(m+f0)*P; a,b=np.searchsorted(t_,[c0-pol,c0+pol])
        if b-a<2000: continue
        e=np.arange(c0-pol,c0+pol+sh,sh); c=np.histogram(t_[a:b],e)[0].astype(float); x=e[:-1]+sh/2; ok=np.zeros(len(x),bool)
        for g0,g1 in g: ok|=(x>g0+sh)&(x<g1-sh)
        if ok.sum()<.45*len(ok): continue
        med=np.median(c[ok]); ok&=c<2.2*np.percentile(c[ok],75); best=None
        for d in np.arange(-380,381,sh):
            w=abs(x-c0-d)<dl/2; i=ok&w; o=ok&~w
            if i.sum()<30 or o.sum()<30: continue
            l=ok&(x>c0+d-dl/2-60)&(x<c0+d-dl/2-4); r=ok&(x>c0+d+dl/2+4)&(x<c0+d+dl/2+60); kr=(l.sum()>10)+(r.sum()>10)
            if kr==0: continue
            mi,mo=c[i].mean(),c[o].mean(); s=i.sum()*o.sum()/(i.sum()+o.sum())*(mo-mi)**2/max(med,.5)
            if mo>mi and (best is None or s>best[0]): best=(s,d)
        if best and best[0]>300: O.append((m,best[1]))
    return O
if __name__=='__main__':
    os.makedirs(VY,exist_ok=True); fs=sorted(glob.glob(DIR+'/*.npz')); t0=time.time(); ZT=[]; M=[]
    for f in fs:
        t,g=chit(f)
        if len(t)<2000: continue
        ZT+=seredina(t,g,Pe,F0); t,nv=vspl(t); M.append((float(t[0]),f,len(t),nv)); np.save(f.replace('.npz','_ch.npy'),t)
    ZT=np.array(ZT); nn=ZT[:,0]; ta=(nn+F0)*Pe+ZT[:,1]-Pe/4; np.save(VY+'/zatm.npy',ZT); M.sort(); print('zatmenij',len(ZT),'nablyudenij',len(M),'fotonov mln',sum(m[2] for m in M)/1e6,'vspl sek',sum(m[3] for m in M),round(time.time()-t0),flush=True)
    def faza0(tm,tn):
        n=np.round((tm-ta[0])/Pe)+nn[0]; o=np.argsort(abs(nn-n))[:12]; d=np.median((ta-nn*Pe)[o]); n0=np.floor((tn-d)/Pe); return d+n0*Pe
    S=[]  # seansy: pereryv bol'she 20000 s
    for t_,f,n,_ in M:
        t=np.load(f.replace('.npz','_ch.npy'))
        if S and t[0]-S[-1][-1]<20000: S[-1]=np.concatenate([S[-1],t])
        else: S.append(t)
    O=[]; K=[]
    for t in S:
        t=np.sort(t); e=faza0(t.mean(),t[0]); u=t-e; fz=(u/Pe)%1.; u=u[abs(fz-.25)*Pe>262.]
        if len(u)<5000: continue
        O.append((t[0]/86400+REFM,u)); c=np.r_[0,np.flatnonzero(np.diff(u)>1200)+1,len(u)]
        for a,b in zip(c[:-1],c[1:]):
            for q in np.array_split(np.arange(a,b),max(1,int(np.ceil((u[b-1]-u[a])/4200)))):
                if len(q)>5000: K.append((t[0]/86400+REFM,u[q]))
    print('seansov',len(O),'kuskov',len(K),'fotonov',sum(len(o[1]) for o in O)/1e6,round(time.time()-t0),flush=True)
    import demod332d as D; f1,f2,a0,a1=550.,554.,.15,1.1; dps=2*np.pi*6/Pe
    # 2) summa: vse i po epoham
    ep={'vse':(0,1e9),'do2000':(0,51650),'2000-04':(51650,53200),'2004-06':(53200,54100),'2006-10':(54100,1e9)}
    for nm,(m0,m1) in ep.items():
        T=[k[1] for k in K if m0<k[0]<m1]
        if len(T)<5: continue
        R=D.poisk(T,Pe,f1,f2,a0,a1,mu=.7,ps0=0.,dps=dps,pad=1.04,kd=1.3); q=R['maks']; o=np.argsort(-q[:,0]); U=[]
        for i in o:
            if all(abs(q[i,1]-x[1])>3e-4 for x in U): U.append(q[i].tolist())
            if len(U)>=6: break
        W=np.array(R['W']); m_=2*W.sum(); s_=np.sqrt(4*(W**2).sum()); g=m_**2/(s_**2/2)/2*1.0; from scipy.stats import gamma; k_=(W.sum())**2/(W**2).sum(); th=2*(W**2).sum()/W.sum(); por=gamma.isf(1e-3/R['ntr'],k_,scale=th)
        print(time.strftime('%H:%M:%S'),'SUMMA',nm,'kuskov',len(T),'mln',round(sum(map(len,T))/1e6,1),'N',R['N'],'shabl',R['shab'],'sek',round(R['sek']),'srednee',round(m_,1),'porog',round(por,1),'|',[(round(x[0],1),round(x[1],5),round(float(np.hypot(x[2],x[3])/2/np.pi/x[1]),4),round(float(np.arctan2(x[3],x[2])*Pe/2/np.pi),1)) for x in U],flush=True)
        json.dump(dict(nm=nm,top=U,por=float(por),m=float(m_)),open(f'{VY}/summa_{nm}.json','w'))
    # 1) kazhdyj seans
    F=open(VY+'/seansy.jsonl','w')
    for i,(mj,u) in enumerate(O):
        R=D.poisk([u],Pe,f1,f2,a0,a1,mu=.7,ps0=0.,dps=dps,pad=1.04,kd=1.3); q=R['maks']; j=int(q[:,0].argmax()); x=q[j]; F.write(json.dumps(dict(mjd=mj,n=len(u),T=float(u[-1]-u[0]),v=float(x[0]),f=float(x[1]),a=float(np.hypot(x[2],x[3])/2/np.pi/x[1]),dt=float(np.arctan2(x[3],x[2])*Pe/2/np.pi),ntr=R['ntr'],por=float(2*np.log(R['ntr']*1e3))))+'\n'); F.flush()
        if i%50==0: print(time.strftime('%H:%M:%S'),i,'iz',len(O),round(R['sek'],1),flush=True)
    print('KONEC',flush=True)
