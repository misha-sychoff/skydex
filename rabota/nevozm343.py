# PRAVKA Fable 2.01.2027: Kusok perevodit LF i Tb v odni edinicy (polnyj potok). Ran'she glubina provala i usilenie linzy byli zavysheny v 2.6-4.5 raza (potok po yadru / znachenie stopki v piksele). Nuzhen chest343.py ryadom.
# N343 nevozm343.py : sobytiya, kotoryh priroda ne delaet ili pochti ne delaet. vse po gotovym spiskam kandidatov i ih krivym bleska
import numpy as np,json,glob,os,re,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import chest343 as CH
from scipy.spatial import cKDTree
B5='grizy'
class Kusok:
    def __init__(s,f):
        z=np.load(f); s.m=json.loads(str(z['meta'])); s.V={k[2:]:z[k] for k in z.files if k.startswith('v_')}; s.f=np.nan_to_num(z['LF'].astype(np.float64)); s.w=z['LE'].astype(np.float64); K=s.m['kad']; s.t=np.array([k[0] for k in K]); s.b=np.array([B5.index(k[1]) for k in K]); s.g=np.array([k[2] for k in K]); s.n=len(s.V.get('y',[]))
        if s.n:   # edinicy: LF -> polnyj potok (popravka yadra 7x7 pri sdvige centra), Tb -> polnyj potok postoyannogo istochnika. Dal'she proval, linz, prov sravnivayut odno s odnim
            see=np.array([k[3] for k in K],float)*4/s.m.get('g',4); s.V['Tb_pix']=s.V['Tb'].copy(); Tb=np.zeros(s.V['Tb'].shape,np.float64)
            for i in range(s.n): dy,dx=float(s.V['dy'][i]),float(s.V['dx'][i]); kp=np.array([CH.edinicy(a,dy,dx)[0] for a in see]); s.f[i]/=kp; s.w[i]*=kp; Tb[i]=np.nan_to_num(CH.tb_potok(s.V['Tb'][i].astype(float),s.b,see,dy,dx))
            s.V['Tb']=Tb
    def okno(s,i): return (s.t>=s.V['t0'][i]-.01)&(s.t<=s.V['t1'][i]+.01)&(s.w[i]>0)
    def cveta(s,i,m=None):
        """srednij potok v kazhdoj polose v okne, oshibka (s dobavkoj 5 %)"""
        m=s.okno(i) if m is None else m; F=np.full(5,np.nan); E=np.full(5,np.inf)
        for c in range(5):
            j=m&(s.b==c)
            if j.any(): w2=s.w[i,j]**2; F[c]=(s.f[i,j]*w2).sum()/w2.sum(); E[c]=np.hypot(w2.sum()**-.5,.05*abs(F[c]))
        return F,E
def pereezd(s,ok,rmin=3,rmax=60,smesh=0.):
    """zvezda ischezla zdes' i v to zhe vremya poyavilas' ryadom s temi zhe potokami vo vseh cvetah. smesh - sdvig mest plyusov dlya kontrolya"""
    V=s.V; P=np.flatnonzero(ok&(V['zn']>0)); M=np.flatnonzero(ok&(V['zn']<0)); o=[]
    if not len(P) or not len(M): return o
    C={i:s.cveta(i) for i in np.r_[P,M]}; T=cKDTree(np.c_[V['y'][P]+smesh,V['x'][P]+smesh])
    for i in M:
        for j in T.query_ball_point([V['y'][i],V['x'][i]],rmax):
            j=P[j]; r=np.hypot(V['y'][j]+smesh-V['y'][i],V['x'][j]+smesh-V['x'][i])
            if r<rmin: continue
            a,b=max(V['t0'][i],V['t0'][j]),min(V['t1'][i],V['t1'][j]); u=max(V['t1'][i],V['t1'][j])-min(V['t0'][i],V['t0'][j])
            if b-a<.6*u: continue
            (F1,E1),(F2,E2)=C[i],C[j]; k=np.isfinite(F1)&np.isfinite(F2)&(E1<abs(np.nan_to_num(F1))/4+1e-9)&(E2<abs(np.nan_to_num(F2))/4+1e-9)
            if k.sum()<2: continue
            c2=(((F1+F2)[k])**2/(E1**2+E2**2)[k]).sum(); o.append(dict(c=s.m['nm'][:-4],i=int(i),j=int(j),r=round(float(r),1),npol=int(k.sum()),c2=round(float(c2),1),S1=float(V['S'][i]),S2=float(V['S'][j]),F1=np.round(F1,1).tolist(),F2=np.round(F2,1).tolist()))
    return o
def proval(s,i):
    """glubokij proval postoyannoj zvezdy, odinakovyj vo vseh cvetah"""
    F,E=s.cveta(i); Tb=s.V['Tb'][i].astype(float); k=np.isfinite(F)&(Tb>0)&(E<.12*np.maximum(Tb,1e-9))
    if k.sum()<2: return None
    d=-F[k]/Tb[k]; e=E[k]/Tb[k]; dm=(d/e**2).sum()/(1/e**2).sum(); return dict(gl=float(dm),c2=float((((d-dm)/np.hypot(e,.04))**2).sum()/(k.sum()-1)),npol=int(k.sum()),d=np.round(d,2).tolist(),pol=''.join(B5[c] for c in np.flatnonzero(k)))
def grebenka(s,i,dt=6.):
    """yarko v dvuh polosah i pusto v polose mezhdu nimi, snyatoj v te zhe dni"""
    m=s.okno(i); best=None
    for c in range(1,4):
        jc=np.flatnonzero(m&(s.b==c))
        for q in np.unique(np.round(s.t[jc])):
            u=jc[np.abs(s.t[jc]-q)<.6]; w2=s.w[i,u]**2; fc=(s.f[i,u]*w2).sum()/w2.sum()*s.V['zn'][i]; ec=w2.sum()**-.5
            L=m&(s.b<c)&(np.abs(s.t-q)<dt); R=m&(s.b>c)&(np.abs(s.t-q)<dt)
            if not L.any() or not R.any(): continue
            o=[]
            for D in (L,R): w2=s.w[i,D]**2; o.append(((s.f[i,D]*w2).sum()/w2.sum()*s.V['zn'][i],w2.sum()**-.5))
            fm=min(o[0][0],o[1][0]); em=max(o[0][1],o[1][1])
            if fm<6*em: continue
            z=(.5*fm-fc)/np.hypot(ec,.5*em)
            if best is None or z>best['z']: best=dict(z=float(z),pol=B5[c],den=float(q),fc=round(float(fc),1),ec=round(float(ec),1),l=round(float(o[0][0]),1),p=round(float(o[1][0]),1))
    return best
def obryv(s,i):
    """rost ne menee chem v 3 nochi i obryv do nulya srazu posle maksimuma. vozvrashchaet (rost, obryv) v sutkah i glubinu"""
    zn=s.V['zn'][i]; a=(s.t>s.V['t0'][i]-60)&(s.t<s.V['t1'][i]+60)&(s.w[i]>0); best=None
    for c in range(5):
        j=np.flatnonzero(a&(s.b==c)); j=j[np.argsort(s.t[j])]
        if len(j)<4: continue
        n=np.round(s.t[j]); U=np.unique(n); F=np.array([(s.f[i,j][n==u]*s.w[i,j][n==u]**2).sum()/(s.w[i,j][n==u]**2).sum()*zn for u in U]); E=np.array([(s.w[i,j][n==u]**2).sum()**-.5 for u in U]); k=int(np.argmax(F))
        if F[k]<8*E[k] or k<2 or k+1>=len(U): continue
        posle=F[k+1]; 
        if posle+2*E[k+1]>.3*F[k]: continue
        do=(F[:k+1]>3*E[:k+1]).sum(); 
        if do<3: continue
        r=dict(pol=B5[c],rost=float(U[k]-U[:k+1][F[:k+1]>3*E[:k+1]].min()),obr=float(U[k+1]-U[k]),F=np.round(F[max(0,k-4):k+3],1).tolist(),U=U[max(0,k-4):k+3].tolist())
        if best is None or r['rost']/r['obr']>best['rost']/best['obr']: best=r
    return best
def hory(s,idx,rmin=5,nmin=6):
    """dve dalekie peremennye zvezdy menyayutsya odinakovo: korrelyaciya otnositel'nyh krivyh. kontrol': vtoraya krivaya sdvinuta po kadram"""
    if len(idx)<2: return []
    f=s.f[idx]*1.; w=s.w[idx]; z=np.where(w>0,f*np.minimum(w,1/(np.maximum(.03*s.V['T'][idx][:,None],1e-9))),0.); ok=(w>0).astype(float)
    for c in range(5):
        j=s.b==c
        if j.any(): z[:,j]-=(z[:,j].sum(1)/np.maximum(ok[:,j].sum(1),1))[:,None]*ok[:,j]
    z=np.clip(z,-8,8); N=ok@ok.T; A=(z*z)@ok.T; R=(z@z.T)/np.sqrt(np.maximum(A*A.T,1e-9)); i,j=np.triu_indices(len(idx),1); r=np.hypot(s.V['y'][idx][i]-s.V['y'][idx][j],s.V['x'][idx][i]-s.V['x'][idx][j]); k=(r>rmin)&(N[i,j]>=20); return [(int(idx[a]),int(idx[b]),float(R[a,b]),int(N[a,b]),float(q)) for a,b,q in zip(i[k],j[k],r[k]) if R[a,b]>.5]
