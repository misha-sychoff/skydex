# N343 spis343.py : spisok yacheek Pan-STARRS: python3 spis343.py nep <RA> <Dec> <N> <vyh.json>   |   sluch <N> <seed> <vyh.json>
import sys,re,json,time,numpy as np; sys.path.insert(0,'/content/ps'); import ps1kub as K; from concurrent.futures import ThreadPoolExecutor
import requests
S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=64,max_retries=4))
def L(p,d=None,mx=1000,tok=None):
    q={'list-type':'2','prefix':p,'max-keys':str(mx)}
    if d: q['delimiter']=d
    if tok: q['continuation-token']=tok
    t=S.get(K.B,params=q,timeout=60).text; m=re.search(r'<NextContinuationToken>([^<]+)<',t); return re.findall(r'<CommonPrefixes><Prefix>([^<]+)<',t),[(a,int(n)) for a,n in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',t,flags=re.S)],(m.group(1) if m else None)
def ug(r1,d1,r2,d2): r1,d1,r2,d2=map(np.radians,(r1,d1,r2,d2)); return np.degrees(np.arccos(np.clip(np.sin(d1)*np.sin(d2)+np.cos(d1)*np.cos(d2)*np.cos(r1-r2),-1,1)))
def sh(u):
    t=S.get(K.B+u,headers={'Range':'bytes=0-28799'},timeout=60).content.decode('latin1'); g=lambda k: float(re.search(r'%s\s*=\s*([-+0-9.Ee]+)'%k,t).group(1)); return g('CRVAL1'),g('CRVAL2'),g('CRPIX1'),g('CRPIX2'),g('ZNAXIS1'),g('ZNAXIS2')
RX=re.compile(r'\.wrp\.[grizy]\.\d+_\d+\.(mask\.)?fits$')
def yach(a):
    c,s=a
    try:
        f=[x for x in L(f'{K.PR}{c}/{s:03d}/')[1] if RX.search(x[0])]
        if not f: return None
        r0,d0,x0,y0,n1,n2=sh(f[0][0]); xi=-((n1/2+.5)-x0)*.25/3600*np.pi/180; et=((n2/2+.5)-y0)*.25/3600*np.pi/180; D0=np.radians(d0); rho=max(np.hypot(xi,et),1e-12); cc=np.arctan(rho); de=np.arcsin(np.cos(cc)*np.sin(D0)+et*np.sin(cc)*np.cos(D0)/rho); ra=r0+np.degrees(np.arctan2(xi*np.sin(cc),rho*np.cos(D0)*np.cos(cc)-et*np.sin(D0)*np.sin(cc)))
        return dict(c=c,s=s,ra=float(ra%360),de=float(np.degrees(de)),n=sum('.mask.' not in x for x,_ in f),gb=round(sum(y for _,y in f)/1e9,3))
    except Exception: return None
if __name__=='__main__':
    P=[];tok=None
    while True:
        p,_,tok=L(K.PR,'/',tok=tok); P+=[x.split('/')[-2] for x in p]
        if not tok: break
    ex=ThreadPoolExecutor(48)
    if sys.argv[1]=='nep':
        ra,de,N=float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])
        def ce(c):
            for s in ('050','055','045','005','095'):
                f=[x for x in L(f'{K.PR}{c}/{s}/',mx=60)[1] if RX.search(x[0])]
                if f:
                    try: return (c,*sh(f[0][0])[:2])
                    except Exception: pass
        C=[x for x in ex.map(ce,P) if x]; d=ug(np.array([x[1] for x in C]),np.array([x[2] for x in C]),ra,de); R=np.sqrt(N*.16/np.pi)+3.2; Z=[(C[i][0],s) for i in np.flatnonzero(d<R) for s in range(100)]; Y=[y for y in ex.map(yach,Z) if y]
        for y in Y: y['r']=float(ug(y['ra'],y['de'],ra,de))
        Y.sort(key=lambda y:y['r']); Y=Y[:N]
    else:
        N=int(sys.argv[2]); rng=np.random.default_rng(int(sys.argv[3])); Z=[(P[rng.integers(len(P))],int(rng.integers(100))) for _ in range(int(N*1.6))]; Y=[y for y in ex.map(yach,Z) if y and y['n']>=30][:N]
    json.dump(Y,open(sys.argv[-1],'w')); print(len(Y),'yacheek',round(sum(y['gb'] for y in Y)),'GB kadrov',sum(y['n'] for y in Y),Y[0])
