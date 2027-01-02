# N357 ischez.py : vtoroj prohod v polnom razreshenii dlya mest, izmenivshihsya navsegda (nev2_343 'navsegda'): yarkie sezony protiv ostal'nyh. python3 ischez.py <tab_x.xz> <vyhod.pkl> <processov> [skolko_kontrolya]
import sys,os,json,time,lzma,pickle,numpy as np; sys.path.insert(0,'/content/nb3'); import lupa_n as L, konv343 as KV
def lupm(r):
    try:
        m=L.PUT[r['c']]; kd=m['kad']; g=m['g']; Y=int(round(g*r['y']+(g-1)/2)); X=int(round(g*r['x']+(g-1)/2)); t=np.array([k['mjd'] for k in kd]); f=np.array([k['f'] for k in kd]); see=np.array([k['see'] for k in kd]); gp=np.array([k['gp'] for k in kd]); v=np.zeros(len(t),bool)
        for a,b in r['yark']: v|=(t>=a-.5)&(t<=b+.5)
        cv=set(r['cv']); pr=L.K.PR+f"{m['y']['c']}/{m['y']['s']:03d}/"; I=np.flatnonzero(v&np.isin(f,list(cv))&(see<2.)); I=I[np.argsort(see[I])][:14]; J=[]; bd=sorted(set(f[I]))
        for b in bd: j=np.flatnonzero((~v)&(f==b)&(see<2.)); J+=j[np.argsort(see[j])][:max(3,int(14/max(len(bd),1)))].tolist()
        o={}
        for i in list(I)+J:
            q=L.kusok((pr+kd[i]['im'],Y,X,kd[i]['k']))
            if q is not None: o[int(i)]=q
        A=[int(i) for i in I if int(i) in o]; B=[int(i) for i in J if int(i) in o]
        if len(A)<2 or len(B)<2: return r['id'],None
        SB,_=L.stopka([o[i] for i in B],see[B]/.25); SA,_=L.stopka([o[i] for i in A],see[A]/.25); R={}
        for b in bd: j=[i for i in B if f[i]==b]; R[b]=L.stopka([o[i] for i in j],see[j]/.25)[0] if len(j)>1 else SB
        D=[(o[i][0]-R[f[i]],o[i][1],o[i][2]) for i in A]; fw=see[A]/.25; p=L.podgon(D,fw,nac=(0.,0.)); p0=L.podgon([o[i] for i in B],see[B]/.25,shir=(1.,),mx=0.,nac=(p['dy'],p['dx']))
        SD,_=L.stopka(D,fw); a,e=p['a'],p['e']; S=float((a/e**2).sum()/np.sqrt((1/e**2).sum())); xi=-(X+1+p['dx']-m['crpix'][0])*.25/206265; et=(Y+1+p['dy']-m['crpix'][1])*.25/206265; r0,d0=np.radians(m['crval']); q=np.cos(d0)-et*np.sin(d0); ra=float(np.degrees(r0+np.arctan2(xi,q))%360); dec=float(np.degrees(np.arctan2((np.sin(d0)+et*np.cos(d0)),np.hypot(xi,q))))
        st=np.stack([SA,SB,SD]); u=np.maximum(np.abs(st).max((1,2)),1e-6); return r['id'],dict(sh=p['sh'],d1=p['d1'],chi=p['chi'],chi0=p['chi0'],nk=len(A),nv2=len(B),Sl=S,rz=0.,nms=0,vneS=float((p0['a']/p0['e']**2).sum()/np.sqrt((1/p0['e']**2).sum())),vneF=float((p0['a']/p0['e']**2).sum()/(1/p0['e']**2).sum()),ra1=ra,de1=dec,kad=[(round(float(t[i]),4),f[i],round(float(x),2),round(float(y),2),int(gp[i]),kd[i]['im']) for i,x,y in zip(A,a,e)],kadB=[(round(float(t[i]),4),f[i],round(float(x),2),round(float(y),2),int(gp[i])) for i,x,y in zip(B,p0['a'],p0['e'])],st=np.clip(st/u[:,None,None]*127,-127,127).astype(np.int8),stu=u.tolist())
    except Exception as ex: return r['id'],dict(er=repr(ex)[:150])
if __name__=='__main__':
    import multiprocessing as mp
    N=pickle.load(lzma.open(sys.argv[1]))['N']; nk=int(sys.argv[4]) if len(sys.argv)>4 else 700; rng=np.random.default_rng(5); K=[r for r in N if r['vid']=='kontrol']; Z=[r for r in N if r['vid']!='kontrol']+[K[i] for i in rng.permutation(len(K))[:nk]]; P={}; W=[]; t0=time.time()
    for c in sorted({r['c'] for r in Z}):
        m=json.loads(str(np.load(f'/content/nb3/karta/{c}.npz')['meta'])); P[c]=dict(g=m['g'],y=m['y'],crval=m['crval'],crpix=m['crpix'],sez=m['sez'],kad=[dict(mjd=k[0],f=k[1],see=k[3],im=i,k=kk,gp=(int(k[2]) if isinstance(k[2],(int,float)) else 0)) for k,i,kk in zip(m['kad'],m['im'],m['kk'])])
    for r in Z:
        sz=P[r['c']]['sez']; yk=[(a[0],a[1]) for q,a in zip(r['gruppa'],sz) if (q=='1')==(r['znakD']>0)]; cv=[x[0] for x in r['cveta'] if abs(x[2])>4*max(x[3],1e-6)]; W.append(dict(id=f"{r['c']}_{r['vid'][0]}{r['i']}",c=r['c'],y=r['y'],x=r['x'],yark=yk,cv=cv or [x[0] for x in r['cveta']]))
    print(len(W),'zadach',round(time.time()-t0),flush=True); H={}
    with mp.get_context('fork').Pool(int(sys.argv[3]),initializer=L.nachalo,initargs=(P,)) as pool:
        for n,(i,d) in enumerate(pool.imap_unordered(lupm,W),1):
            H[i]=d
            if n%100==0 or n==len(W): print(n,len(W),round(time.time()-t0),flush=True); pickle.dump(dict(H=H,Z={w['id']:dict(r,yark=w['yark']) for w,r in zip(W,Z)}),open(sys.argv[2]+'.ch','wb')); os.replace(sys.argv[2]+'.ch',sys.argv[2])
    print('KONEC',flush=True)
