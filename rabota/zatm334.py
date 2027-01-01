# N334 zatm334.py <zadanie.json> : zatmennye dvojnye, faza iz zatmenij, chastota neizvestna; summa kuskov i luchshee v kazhdom kuske, polosami po 4 Gc
import sys,os,glob,json,time,numpy as np,pandas as pd
sys.path.insert(0,'/content/orb'); import exo332 as E
from scipy.stats import gamma
Z=json.load(open(sys.argv[1])); REF=Z.get('ref',49353.000696574074); P=Z['P']; F0=Z['F0']; VY='/content/orb/vy/'+Z['imya']; os.makedirs(VY,exist_ok=True)
def chit(f):
    if f.endswith('.npy'): t=np.load(f); return t,np.array([[t[0],t[-1]]])
    z=np.load(f); t,p,g=z['t'],z['p'],z['g']; G=256 if p.max()>63 else 64 if p.max()>31 else 32 if p.max()>15 else 16; l=Z.get('kan',{'256':45,'64':24,'32':12,'16':8})[str(G)]; return t[p<=l],g
def podgotovka():
    fs=sorted(glob.glob(Z['dir']+'/*.npz')); ZT=[]; M=[]; t0=time.time()
    for f in fs:
        t,g=chit(f)
        if len(t)<1000: continue
        ZT+=E.seredina(t,g,P,F0,dl=Z['dl'],pol=Z['dl']/2+650.,sh=Z.get('sh',2.)); M.append((float(t[0]),f))
    ZT=np.array(ZT); nn=ZT[:,0]; ta=(nn+F0)*P+ZT[:,1]-P/4; np.save(VY+'/zatm.npy',ZT); M.sort(); print('zatmenij',len(ZT),'sdvigi',np.round(np.percentile(ZT[:,1],[5,25,50,75,95]),1),flush=True)
    def faza0(tm,tn):
        n=np.round((tm-ta[0])/P)+nn[0]; o=np.argsort(abs(nn-n))[:Z.get('sos',12)]; d=np.median((ta-nn*P)[o]); return d+np.floor((tn-d)/P)*P
    K=[]
    for _,f in M:
        t,g=chit(f); t,nv=E.vspl(t)
        if len(t)<2000: continue
        e=faza0(t.mean(),t[0]); u=t-e; fz=(u/P)%1.; u=u[abs(fz-.25)*P>Z['dl']/2+12]; 
        if len(u)<2000: continue
        c=np.r_[0,np.flatnonzero(np.diff(u)>1200)+1,len(u)]
        for a,b in zip(c[:-1],c[1:]):
            if b-a<2000: continue
            for q in np.array_split(np.arange(a,b),max(1,int(np.ceil((u[b-1]-u[a])/Z.get('kusok',4000.))))):
                if len(q)>Z.get('minf',5000) and u[q[-1]]-u[q[0]]>300: K.append((t[0]/86400+REF,u[q]))
    print('kuskov',len(K),'mln',round(sum(len(k[1]) for k in K)/1e6,1),round(time.time()-t0),flush=True); return K
if __name__=='__main__':
    import demod332e as D
    K=podgotovka()
    if Z.get('polob'): K=[(m,u+P/2) for m,u in K]   # kontrol': orbita na pol-oborota
    T=[k[1] for k in K]; mj=[k[0] for k in K]; F=open(VY+'/polosy'+Z.get('sfx','')+'.jsonl','a'); f=Z['f1']; t0=time.time(); best=[]
    while f<Z['f2']:
        f2=min(f+Z.get('sh_f',4.),Z['f2']); R=D.poisk(T,P,f,f2,Z['a0'],Z['a1'],mu=.7,ps0=0.,dps=2*np.pi*Z.get('dt',4.)/P,pad=1.04,kd=1.3,po=True); q=R['maks']; i=int(q[:,0].argmax()); W=np.array(R['W']); k_=W.sum()**2/(W**2).sum(); th=2*(W**2).sum()/W.sum(); lp=float(gamma.logsf(q[i,0],k_,scale=th)/np.log(10)+np.log10(R['ntr'])); po=R['po']; ks=sorted([(round(p[0],1),round(p[1],5),round(float(np.hypot(p[2],p[3])/2/np.pi/p[1]),4),round(float(np.arctan2(p[3],p[2])*P/2/np.pi),1),round(mj[j],3),len(T[j])) for j,p in enumerate(po)],reverse=True)[:4]
        r=dict(f1=f,f2=f2,v=float(q[i,0]),f=float(q[i,1]),a=float(np.hypot(q[i,2],q[i,3])/2/np.pi/q[i,1]),dt=float(np.arctan2(q[i,3],q[i,2])*P/2/np.pi),lp=lp,sr=float(2*W.sum()),ntr=R['ntr'],shab=R['shab'],kus=ks,sek=R['sek']); F.write(json.dumps(r)+'\n'); F.flush(); best.append((lp,round(r['f'],5),round(r['a'],4),round(r['dt'],1)))
        if int(f/4)%10==0 or lp<-2 or ks[0][0]>58: print(time.strftime('%H:%M:%S'),f,f2,'lg',round(lp,2),'f',round(r['f'],5),'a',round(r['a'],4),'dt',round(r['dt'],1),'kus',ks[:2],'sek',round(R['sek'],1),'| luchshie',sorted(best)[:3],flush=True)
        f=f2
    print('KONEC',sorted(best)[:5],round(time.time()-t0),flush=True)
