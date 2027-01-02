# N343 real343.py : set' "nastoyashchaya vspyshka ili brak" po vyrezkam lupy (3 stopki 49x49: v okne, vne okna, raznost').
# python3 real343.py konv/tab.pkl real.pkl [vesa.npz]   ->  real.pkl: {id: veroyatnost' "nastoyashchaya"} (srednee 5 setej x 8 povorotov)
# Rabotaet bez videokarty: esli est' torch, schitaet im na yadrah; esli net - chistym numpy (medlennee raz v 10).
import sys,os,pickle,numpy as np
NCH=5; OBR=45
def kol(v,lo=6):
    """shum stopki po kajme shirinoj lo"""
    m=np.ones(v.shape,bool); m[lo:-lo,lo:-lo]=False; q=v[m]; return 1.4826*np.median(np.abs(q-np.median(q)))
def vhod(r):
    """kandidat tablicy -> (5,49,49) float32 i chisla (16,) float32. Tol'ko to, chto daet lupa: nikakih galaktik, nochej i polozhenij kamery"""
    st=r['st'].astype(np.float32); u=np.asarray(r['stu'],np.float32); v=st*u[:,None,None]/127.; X=np.zeros((NCH,49,49),np.float32); sg=[]
    for j in range(3): s=max(kol(v[j]),.6*u[j]/127.); sg.append(s); X[j]=np.arcsinh(v[j]/(2*s))/4.
    X[3]=st[0]/127.; X[4]=st[2]/127.
    kd=r.get('kad') or []; a=np.array([k[2] for k in kd],float); e=np.array([max(k[3],1e-3) for k in kd],float); t=np.array([k[0] for k in kd],float)
    if len(a): w=1/e**2; fm=(a*w).sum()/w.sum(); c2=((a-fm)**2*w).sum()/max(len(a)-1,1)
    else: fm,c2=1.,0.
    raz=0.
    if len(a)>1:
        n=np.floor(t-.1); q=[]
        for x in set(n):
            j=n==x
            if j.sum()>1: w=1/e[j]**2; m=(a[j]*w).sum()/w.sum(); q.append(((a[j]-m)**2*w).sum()/(j.sum()-1))
        raz=float(np.mean(q)) if q else 0.
    g=lambda k,d=0.: float(r.get(k,d) if r.get(k,d)==r.get(k,d) else d); Sl=max(g('Sl',10.),1.)
    Z=[np.log10(Sl)/2,g('sh',1.),np.log1p(max(g('d1'),0.))/5,np.log1p(max(g('chi',1.),0.)),np.log1p(max(g('chi0',1.),0.))/5,np.clip(g('rz',-1.),-1,6)/3,np.arcsinh(g('vneS')/5)/3,np.clip(g('vneF')/max(abs(fm),1e-3),-2,2),g('myag'),np.arcsinh(g('zs'))/3,np.log1p(max(g('sk'),0.)),g('nms')/max(g('nk',1.),1.),np.log1p(raz)/3,np.log10(max(u[2]/sg[2],1.))/3,np.log10(max(u[0]/sg[0],1.))/3,np.log10(max(u[1]/sg[1],1.))/3]
    return X,np.nan_to_num(np.array(Z,np.float32),posinf=3.,neginf=-3.)
def povoroty(X):
    """8 povorotov i otrazhenij (gruppa kvadrata), X: (...,H,W)"""
    o=[]
    for k in range(4):
        y=np.rot90(X,k,(-2,-1)); o+=[y,y[...,::-1]]
    return o
# --- set' chistym numpy (vesa so slitoj normirovkoj) ---
def svertka(x,W,b):
    n,c,h,w=x.shape; p=np.zeros((n,c,h+2,w+2),np.float32); p[:,:,1:-1,1:-1]=x; s=np.lib.stride_tricks.sliding_window_view(p,(3,3),axis=(2,3)); return np.tensordot(s,W,axes=([1,4,5],[1,2,3])).transpose(0,3,1,2)+b[None,:,None,None]
def szhat2(x): n,c,h,w=x.shape; h2,w2=h//2,w//2; return x[:,:,:h2*2,:w2*2].reshape(n,c,h2,2,w2,2).max((3,5))
def pryamo(V,X,Z):
    """V - slovar' vesov odnoj seti; X (n,5,45,45); Z (n,16) -> logit (n,)"""
    x=X; relu=lambda a: np.maximum(a,0.)
    for i,sz in zip(range(6),(0,1,0,1,1,0)):
        x=relu(svertka(x,V[f'c{i}w'],V[f'c{i}b']))
        if sz: x=szhat2(x)
    f=np.concatenate([x.mean((2,3)),x.max((2,3))],1)
    if 'z0w' in V: f=np.concatenate([f,relu(((Z-V['zm'])/V['zs'])@V['z0w'].T+V['z0b'])],1)
    f=relu(f@V['f0w'].T+V['f0b']); return (f@V['f1w'].T+V['f1b'])[:,0]
def pryamo_t(V,X,Z):
    import torch,torch.nn.functional as F
    with torch.no_grad():
        T=lambda a: torch.from_numpy(np.ascontiguousarray(a)); x=T(X)
        for i,sz in zip(range(6),(0,1,0,1,1,0)):
            x=F.relu(F.conv2d(x,T(V[f'c{i}w']),T(V[f'c{i}b']),padding=1))
            if sz: x=F.max_pool2d(x,2)
        f=torch.cat([x.mean((2,3)),x.amax((2,3))],1)
        if 'z0w' in V: f=torch.cat([f,F.relu(F.linear((T(Z)-T(V['zm']))/T(V['zs']),T(V['z0w']),T(V['z0b'])))],1)
        f=F.relu(F.linear(f,T(V['f0w']),T(V['f0b']))); return F.linear(f,T(V['f1w']),T(V['f1b']))[:,0].numpy()
def seti(fn):
    z=np.load(fn); n=int(z['nset']); return [{k[len(f's{i}_'):]:z[k].astype(np.float32) for k in z.files if k.startswith(f's{i}_')} for i in range(n)],float(z['T95']) if 'T95' in z.files else np.nan
def ocenka(Xs,Zs,S,kakie=None,pach=256,numpy_=False):
    """Xs (n,5,49,49), Zs (n,16) -> veroyatnost' (n,nset): srednij logit po 8 povorotam dlya kazhdoj seti"""
    try:
        if numpy_: raise ImportError
        import torch; torch.set_num_threads(max(1,min(4,os.cpu_count() or 1))); f=pryamo_t
    except ImportError: f=pryamo
    a=(49-OBR)//2; O=np.zeros((len(Xs),len(S)),np.float32)
    for i in range(0,len(Xs),pach):
        P=povoroty(Xs[i:i+pach,:,a:a+OBR,a:a+OBR])
        for k,V in enumerate(S):
            if kakie is not None and k not in kakie: continue
            O[i:i+pach,k]=np.mean([f(V,np.ascontiguousarray(p),Zs[i:i+pach]) for p in P],0)
    return O
def sigm(x): return 1/(1+np.exp(-x))
if __name__=='__main__':
    ft,fo=sys.argv[1],sys.argv[2]; fv=sys.argv[3] if len(sys.argv)>3 else os.path.join(os.path.dirname(os.path.abspath(__file__)),'real343_vesa.npz')
    S,T95=seti(fv); R=pickle.load(open(ft,'rb'))['R']; I=[i for i,r in R.items() if r.get('st') is not None and r.get('stu') is not None]
    V=[vhod(R[i]) for i in I]; X=np.stack([v[0] for v in V]) if V else np.zeros((0,NCH,49,49),np.float32); Z=np.stack([v[1] for v in V]) if V else np.zeros((0,16),np.float32)
    L=ocenka(X,Z,S).mean(1); P=sigm(L); pickle.dump(dict(p={i:float(p) for i,p in zip(I,P)},T95=T95,opis="p - veroyatnost' 'nastoyashchaya' (srednee setej); T95 - porog, pri kotorom sohranyaetsya 95% izvestnyh sverhnovyh"),open(fo,'wb'))
    print('kandidatov s vyrezkami',len(I),'iz',len(R),'| vyshe poroga T95=%.3f:'%T95,int((P>=T95).sum()) if T95==T95 else '-')
