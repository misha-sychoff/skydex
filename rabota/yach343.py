# N343 yach343.py : na kakoj kassete i yachejke kamery GPC1 lezhalo sobytie v kazhdom kadre (po tablice ekspozicij eksp.pkl, bez seti) i kakie yachejki vret kamera.
# Mysl': uchit'sya shumu kamery po chuzhomu nebu: nastoyashchie sobytiya lozhatsya na vse yachejki porovnu, a bol'naya yachejka sobiraet ih v razy bol'she.
import os,json,pickle,numpy as np,pandas as pd; from scipy.spatial import cKDTree
import kamera343 as KA
T_=os.path.dirname(os.path.abspath(__file__))
class Yach:
    def __init__(s,f):
        s.K={c:(np.array(k['u']),np.array(k['v'])) for c,k in json.load(open(T_+'/kamera343.json')).items()}; s.E=pickle.load(open(f,'rb')); s.T=np.array(sorted(s.E)); s.X=KA.xyz([s.E[t]['ra'] for t in s.T],[s.E[t]['de'] for t in s.T]); s.D=cKDTree(s.X); s.F=np.array([s.E[t]['f'] for t in s.T])
    def kam(s,ra,de,z): x,y=KA.sky2tan(ra,de,z['ra'],z['de']); a=np.radians(z['pa']); return x*np.cos(a)-y*np.sin(a)-z['sd'][0],x*np.sin(a)+y*np.cos(a)-z['sd'][1]
    def na(s,ra,de,z):
        x,y=s.kam(np.atleast_1d(ra).astype(float),np.atleast_1d(de).astype(float),z); A=KA.f6(x,y); ch=np.zeros(len(x),dtype='<U4'); u=np.full(len(x),-1.); v=u.copy()
        for c,(cu,cv) in s.K.items(): a=A@cu; b=A@cv; k=(a>-3)&(a<4849)&(b>-3)&(b<4871); ch[k]=c; u[k]=a[k]; v[k]=b[k]
        return ch,u,v
    def okna(s,ra,de,t0,t1):
        """vse pary sobytie-ekspoziciya v okne [t0,t1]: tablica n,t,f,ch,u,v,cu,cv"""
        ra,de=np.asarray(ra,float),np.asarray(de,float); L=s.D.query_ball_point(KA.xyz(ra,de),np.radians(1.75)); I=[];J=[]
        for i,(l,a,b) in enumerate(zip(L,t0,t1)): l=np.array(l,int); l=l[(s.T[l]>=a-.002)&(s.T[l]<=b+.002)] if len(l) else l; I+=[i]*len(l); J+=l.tolist()
        return s._po(ra,de,np.array(I,int),np.array(J,int))
    def kadry(s,ra,de,TT):
        """TT - spisok spiskov momentov (po sobytiyu)"""
        I=[];J=[]
        for i,tt in enumerate(TT):
            for t in tt: j=int(np.searchsorted(s.T,t)); j=min((abs(s.T[q]-t),q) for q in (max(j-1,0),min(j,len(s.T)-1))); (I.append(i),J.append(j[1])) if j[0]<2e-4 else None
        return s._po(np.asarray(ra,float),np.asarray(de,float),np.array(I,int),np.array(J,int))
    def _po(s,ra,de,I,J):
        if not len(I): return pd.DataFrame(columns=['n','t','f','ch','u','v','cu','cv'])
        o=np.argsort(J,kind='stable'); I,J=I[o],J[o]; ch=np.zeros(len(I),dtype='<U4'); u=np.full(len(I),-1.); v=u.copy(); g=np.r_[np.flatnonzero(np.r_[True,np.diff(J)>0]),len(J)]
        for a,b in zip(g[:-1],g[1:]): ch[a:b],u[a:b],v[a:b]=s.na(ra[I[a:b]],de[I[a:b]],s.E[s.T[J[a]]])
        Y=pd.DataFrame(dict(n=I,t=s.T[J],f=s.F[J],ch=ch,u=u,v=v)); Y=Y[Y.ch!=''].copy(); Y['cu']=np.clip(Y.u//608,0,7).astype(int); Y['cv']=np.clip(Y.v//608.5,0,7).astype(int); return Y.sort_values(['n','t']).reset_index(drop=True)

def plohie(k,por=2.2):
    """k: [[kasseta,cu,cv,skol'ko sobytij],...] -> mnozhestvo bol'nyh yacheek: v por raz i na 5 sigma bol'she mediany"""
    m=float(np.median([a[3] for a in k])); return {(a[0],int(a[1]),int(a[2])) for a in k if a[3]>max(por*m,m+5*np.sqrt(m))}
def dolya(S,W,feksp,fk):
    """dlya kazhdoj stroki W: kakaya dolya sily (a/e)^2 yarkih kadrov lezhit v bol'nyh yachejkah kamery; nan - net ekspozicij v tablice"""
    Y=Yach(feksp); B=plohie(json.load(open(fk))); TT=[];VV=[]
    for i in W.id: kd=[x for x in (S['R'][i].get('kad') or []) if x[2]>0]; TT.append([x[0] for x in kd]); VV.append({round(x[0],3):(x[2]/max(x[3],1e-9))**2 for x in kd})
    y=Y.kadry(W.ra1.values,W.de1.values,TT); o=np.full(len(W),np.nan)
    if not len(y): return o
    y['b']=[(a,b,c) in B for a,b,c in zip(y.ch,y.cu,y.cv)]; y['ves']=[VV[n].get(round(t,3),VV[n].get(round(t+.001,3),VV[n].get(round(t-.001,3),0.))) for n,t in zip(y.n,y.t)]
    for n,g in y.groupby('n'): o[n]=float((g.ves*g.b).sum()/max(g.ves.sum(),1e-9)) if g.ves.sum()>0 else np.nan
    return o
