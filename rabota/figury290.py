# N290: risunki dlya obucheniya. pravil'nye (postroyki) i prirodnye (treshchiny, kratery, mnogougol'niki). koordinaty v dolyah razmera, centr 0,0
import numpy as np
NS,ND,NC,NP=90,100,8,12
def poli(v,zam=False):
    v=np.asarray(v,float); w=np.roll(v,-1,0) if zam else None
    return np.c_[v,w] if zam else np.c_[v[:-1],v[1:]]
def prm(w,h,cx=0,cy=0): return poli([(cx-w/2,cy-h/2),(cx+w/2,cy-h/2),(cx+w/2,cy+h/2),(cx-w/2,cy+h/2)],True)
def prav(n,R=.5,f=0): a=f+2*np.pi*np.arange(n)/n; return np.c_[R*np.cos(a),R*np.sin(a)]
def vyp(v):  # vypuklyj mnogougol'nik -> poluploskosti
    v=np.asarray(v,float); c=v.mean(0); O=[]
    for a,b in zip(v,np.roll(v,-1,0)):
        d=b-a; n=np.array([d[1],-d[0]])/(np.hypot(*d)+1e-9)
        if n@(c-a)>0: n=-n
        O.append((n[0],n[1],n@a))
    return O[:8]
def upak(S=(),D=(),C=(),P=(),pir=0,shag=.3):
    s=np.full((NS,4),99.,np.float32); d=np.full((ND,2),99.,np.float32); c=np.full((NC,3),99.,np.float32); p=np.zeros((NP,8,3),np.float32); p[:,:,2]=-99.
    S=np.asarray(S,np.float32).reshape(-1,4)[:NS]; D=np.asarray(D,np.float32).reshape(-1,2)[:ND]; C=np.asarray(C,np.float32).reshape(-1,3)[:NC]
    s[:len(S)]=S; d[:len(D)]=D; c[:len(C)]=C
    for i,q in enumerate(P[:NP]): p[i,:,2]=9.; q=np.asarray(q); p[i,:len(q)]=q
    return s,d,c,p,float(pir),float(shag)
# ---- postroyki
def f_prm(r): w=r.uniform(.3,1); S=[prm(1,w)]; k=int(r.integers(0,3)); S+=[np.array([[-.5+(j+1)/(k+1),-w/2,-.5+(j+1)/(k+1),w/2]]) for j in range(k)]; return upak(np.concatenate(S),shag=min(w,1/(k+1)))
def f_vlozh(r): k=int(r.integers(2,5)); w=r.uniform(.5,1); return upak(np.concatenate([prm(1-j/k*.95,w*(1-j/k*.95)) for j in range(k)]),shag=.5*w/k)
def f_setka(r): m,n=int(r.integers(2,8)),int(r.integers(2,8)); w=min(1,m/n) if m<n else 1; h=min(1,n/m) if n<m else 1; x=np.linspace(-w/2,w/2,m+1); y=np.linspace(-h/2,h/2,n+1); return upak([(a,-h/2,a,h/2) for a in x]+[(-w/2,b,w/2,b) for b in y],shag=w/m)
def f_bloki(r):
    m,n=[(2,2),(3,2),(3,3),(4,2),(4,3),(5,2),(6,2),(2,1),(3,1),(4,1),(5,1),(6,1)][int(r.integers(12))]; g=r.uniform(.2,.5); c=1/m; asp=r.uniform(.6,1.6); hh=c*asp; P=[]
    for i in range(m):
        for j in range(n):
            x,y=-.5+(i+.5)*c,(j-(n-1)/2)*hh; a,b=c*(1-g)/2,hh*(1-g)/2; P.append(vyp([(x-a,y-b),(x+a,y-b),(x+a,y+b),(x-a,y+b)]))
    return upak(P=P,shag=c*min(1,asp)*.7)
def f_platf(r): n=int(r.choice([3,4,4,4,5,6,8])); v=prav(n); v=prm(1,r.uniform(.5,1))[:,:2] if n==4 else v; return upak(P=[vyp(v)],pir=float(r.random()<.5),shag=.5)
def f_mnog(r):
    n=int(r.choice([3,4,5,6,8])); k=int(r.integers(1,4)); S=[poli(prav(n,.5*(1-j/k)),True) for j in range(k)]
    if r.random()<.35: S.append(np.c_[np.zeros((n,2)),prav(n)])
    return upak(np.concatenate(S),shag=.5/k)
def f_dorogi(r):
    g=r.uniform(.05,.14); S=[]
    if r.random()<.5: S+=[(-.5,g/2,.5,g/2),(-.5,-g/2,.5,-g/2)]; x=r.uniform(-.25,.25); S+=[(x-g/2,-.5,x-g/2,.5),(x+g/2,-.5,x+g/2,.5)]
    else:
        x,y=-.5,r.uniform(-.4,.4); d=0
        for _ in range(int(r.integers(3,6))):
            if d==0: x2=x+r.uniform(.25,.5); q=[(x,y+g/2,x2,y+g/2),(x,y-g/2,x2,y-g/2)]; x=x2
            else: y2=y+r.uniform(.25,.5)*(-1 if y>0 else 1); q=[(x+g/2,y,x+g/2,y2),(x-g/2,y,x-g/2,y2)]; y=y2
            S+=q; d=1-d
    return upak(S,shag=g)
def f_tochki(r):
    m,n=int(r.integers(3,9)),int(r.integers(3,9)); hx=r.random()<.35; D=np.array([(i+(.5*(j%2) if hx else 0),j*(.866 if hx else 1)) for i in range(m) for j in range(n)],float); D-=D.mean(0); q=np.abs(D).max()*2; return upak(D=D/q,shag=1/q)
def f_dvaryada(r): k=int(r.integers(5,14)); g=r.uniform(1,3); D=np.array([(i,j*g) for i in range(k) for j in (0,1)],float); D-=D.mean(0); q=max(np.abs(D).max()*2,1); return upak(D=D/q,shag=1/q)
def f_kolca(r):
    k=int(r.integers(3,7)); C=[(0,0,.5*(j+1)/k) for j in range(k)]; S=[]
    if r.random()<.6: n=int(r.integers(4,13)); S=np.c_[prav(n)*r.choice([0,1/k]),prav(n)]
    if r.random()<.3: C=C[-1:]+C[:1]; S=np.c_[prav(8)/k,prav(8)]
    return upak(S,C=C,shag=.5/k)
def f_spiral(r): k=r.uniform(2.5,4.5); a=np.linspace(.6,2*np.pi*k,80); R=.5*a/a[-1]; return upak(poli(np.c_[R*np.cos(a),R*np.sin(a)]),shag=.5/k)
def f_plan(r):
    w=r.uniform(.6,1); Q=[(-.5,-w/2,.5,w/2)]; S=[*prm(1,w)]
    for _ in range(int(r.integers(4,14))):
        i=int(np.argmax([(q[2]-q[0])*(q[3]-q[1])*r.uniform(.4,1) for q in Q])); a,b,c,d=Q.pop(i); t=r.uniform(.3,.7)
        if c-a>d-b: x=a+(c-a)*t; S.append((x,b,x,d)); Q+=[(a,b,x,d),(x,b,c,d)]
        else: y=b+(d-b)*t; S.append((a,y,c,y)); Q+=[(a,b,c,y),(a,y,c,d)]
    return upak(S,shag=float(np.median([min(q[2]-q[0],q[3]-q[1]) for q in Q])))
def f_zvezda(r): n=int(r.integers(4,9)); a=np.pi*np.arange(2*n)/n; R=np.where(np.arange(2*n)%2==0,.5,.5*r.uniform(.4,.7)); return upak(poli(np.c_[R*np.cos(a),R*np.sin(a)],True),shag=.3)
def f_labir(r):
    n=int(r.integers(3,6)); x=y=int(n//2); S=[]
    for _ in range(int(r.integers(6,26))):
        dx,dy=[(1,0),(-1,0),(0,1),(0,-1)][int(r.integers(4))]; a,b=x+dx,y+dy
        if 0<=a<=n and 0<=b<=n: S.append((x,y,a,b)); x,y=a,b
        elif r.random()<.5: x,y=int(r.integers(0,n+1)),int(r.integers(0,n+1))
    S=np.array(S or [(0,0,1,0)],float)/n-.5; return upak(S,shag=1/n)
def f_greben(r): k=int(r.integers(4,12)); L=r.uniform(.35,1); x=np.linspace(-.5,.5,k); S=[(a,-L/2,a,L/2) for a in x]; S+=[(-.5,-L/2,.5,-L/2)] if r.random()<.4 else []; return upak(S,shag=1/(k-1))
POST=[f_prm,f_vlozh,f_setka,f_bloki,f_platf,f_mnog,f_dorogi,f_tochki,f_dvaryada,f_kolca,f_spiral,f_plan,f_zvezda,f_labir,f_greben,f_plan,f_setka,f_bloki]
# ---- priroda
def krug(r,R=.5): a=r.uniform(0,2*np.pi); q=R*np.sqrt(r.random()); return np.array([q*np.cos(a),q*np.sin(a)])
def p_linii(r): return upak([(*(prav(2,.5,a)[0]+o),*(prav(2,.5,a)[1]+o)) for a,o in ((r.uniform(0,np.pi),r.uniform(-.2,.2,2)) for _ in range(int(r.integers(1,4))))],shag=.4)
def p_kratery(r): return upak(C=[(*krug(r,.45),np.exp(r.uniform(np.log(.04),np.log(.35)))) for _ in range(int(r.integers(1,8)))],shag=.3)
def p_voron(r):
    from scipy.spatial import Voronoi
    n=int(r.integers(8,26)); V=Voronoi(r.uniform(-.7,.7,(n,2))); S=[(*V.vertices[a],*V.vertices[b]) for a,b in V.ridge_vertices if a>=0 and b>=0]; S=np.array(S) if S else np.zeros((0,4)); m=np.hypot(S[:,0],S[:,1])<.6; m&=np.hypot(S[:,2],S[:,3])<.6; return upak(S[m],shag=.9/np.sqrt(n))
def p_dyuny(r):
    k=int(r.integers(3,8)); y=np.sort(r.uniform(-.5,.5,k)); S=[]; f=r.uniform(1,4); A=r.uniform(.02,.1)
    for q in y: a,b=np.sort(r.uniform(-.55,.55,2)); b=max(b,a+.25); x=np.linspace(a,b,11); S.append(poli(np.c_[x,q+A*np.sin(2*np.pi*f*x+r.uniform(0,6.3))+np.cumsum(r.normal(0,.012,11))]))
    return upak(np.concatenate(S),shag=1/k)
def p_derevo(r):
    S=[]; Q=[(np.array([0.,-.5]),np.pi/2+r.normal(0,.2),.32)]
    while Q and len(S)<80:
        p,a,L=Q.pop(0); e=p+L*np.array([np.cos(a),np.sin(a)]); S.append((*p,*e))
        if L>.05: Q+=[(e,a+r.uniform(.2,.8),L*r.uniform(.55,.85)),(e,a-r.uniform(.2,.8),L*r.uniform(.55,.85))]
    return upak(S,shag=.2)
def p_otrezki(r): O=[]; [O.append((*(c-q),*(c+q))) for c,q in ((krug(r),r.uniform(.05,.25)*prav(1,1.,r.uniform(0,6.3))[0]) for _ in range(int(r.integers(5,40))))]; return upak(O,shag=.15)
def p_kamni(r): return upak(D=[krug(r) for _ in range(int(r.integers(5,90)))],shag=.15)
def p_neprav(r): n=int(r.integers(3,10)); a=np.sort(r.uniform(0,2*np.pi,n)); R=.5*r.uniform(.5,1,n); v=np.c_[R*np.cos(a),R*np.sin(a)]; return upak(poli(v,True),shag=.4)
def p_skol(r): n=int(r.integers(4,8)); a=np.sort(r.uniform(0,2*np.pi,n)); v=np.c_[np.cos(a),r.uniform(.5,1)*np.sin(a)]*.5; return upak(P=[vyp(v)],shag=.5)
def p_kosye(r):
    b=np.radians(r.uniform(30,72)); S=[]
    for a in (0,b):
        for o in np.sort(r.uniform(-.5,.5,int(r.integers(3,8)))): n=np.array([-np.sin(a),np.cos(a)]); t=np.array([np.cos(a),np.sin(a)]); l,m=np.sort(r.uniform(-.6,.6,2)); m=max(m,l+.3); S.append((*(o*n+l*t),*(o*n+m*t)))
    return upak(S,shag=.17)
def p_ruslo(r): n=20; a=r.normal(0,.4)+np.cumsum(r.normal(0,.35,n)); v=np.cumsum(np.c_[np.cos(a),np.sin(a)],0); v-=v.mean(0); v/=2*np.abs(v).max(); S=[poli(v)]; g=r.uniform(.04,.1); S+=[poli(v+g*np.c_[-np.sin(a),np.cos(a)])] if r.random()<.6 else []; return upak(np.concatenate(S),shag=g)
def p_sloi(r): k=int(r.integers(2,5)); a=np.linspace(0,2*np.pi,19)[:-1]; z=sum(r.normal(0,.12)*np.cos(m*a+r.uniform(0,6.3)) for m in (1,2,3)); S=[]; [S.append(poli(np.c_[np.cos(a),np.sin(a)]*(.42*(q)*(1+z+r.normal(0,.03,18)))[:,None],True)) for q in np.sort(r.uniform(.3,1,k))]; return upak(np.concatenate(S),shag=.5/k)
def p_yamki(r): n=int(r.integers(5,14)); t=np.sort(r.uniform(-.5,.5,n)); return upak(D=np.c_[t,r.uniform(-.6,.6)*t**2+r.normal(0,.02,n)],shag=1/n)
def p_mjat(r):
    m=int(r.integers(3,6)); G=np.stack(np.meshgrid(np.arange(m+1),np.arange(m+1)),-1).reshape(-1,2).astype(float)+r.normal(0,r.uniform(.17,.3),((m+1)**2,2)); S=[]; N=m+1
    for i in range(N):
        for j in range(N):
            if j<m: S.append((*G[i*N+j],*G[i*N+j+1]))
            if i<m: S.append((*G[i*N+j],*G[(i+1)*N+j]))
    return upak(np.array(S)/m-.5,shag=1/m)
def p_valy(r): return upak(P=[vyp((np.c_[np.cos(a),np.sin(a)]*r.uniform(.05,.2)*[1,r.uniform(.4,1)]+krug(r,.4))) for a in (np.sort(r.uniform(0,6.28,6)) for _ in range(int(r.integers(2,12))))],shag=.2)
PRIR=[p_linii,p_kratery,p_voron,p_dyuny,p_derevo,p_otrezki,p_kamni,p_neprav,p_skol,p_kosye,p_ruslo,p_sloi,p_yamki,p_mjat,p_valy,p_voron,p_linii]
def nabor(a):
    sd,n,vid=a; r=np.random.default_rng(sd); F=POST if vid else PRIR; O=[]; T=[]
    while len(O)<n:
        t=int(r.integers(len(F)))
        try: O.append(F[t](r)); T.append(t)
        except Exception: pass
    return [np.stack([o[j] for o in O]) for j in range(4)]+[np.array([o[4] for o in O],np.float32),np.array([o[5] for o in O],np.float32),np.array(T)]
