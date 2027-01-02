# PRAVKA Fable 2.01.2027: vezde vl==-1 vmesto vl<0 (teni podsadok vl==-2 v kazhdom desyatom kuske schitalis' nastoyashchimi sobytiyami); edinicy potoka ispravleny v nevozm343.Kusok.

# N343 nev343.py : poisk nevozmozhnogo po gotovym kuskam karty. python3 nev343.py karta sud nev <processov>
# 1 pereezd (zvezda pogasla zdes' i v tot zhe srok zazhglas' ryadom temi zhe cvetami), 2 rovnyj proval vo vseh cvetah, 3 grebenka, 4 obryv, 5 dve dalekie zvezdy menyayutsya odinakovo, 6 vspyshki cherez ravnye promezhutki
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,glob,time,pickle,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/content/nb3'); sys.path.insert(0,'/content/ps'); import nevozm343 as NV, sud343 as SU
def ravno(s,i,zn=1):
    """otdel'nye yarkie nochi (ne menee 4) lozhatsya na pravil'nuyu setku vremeni luchshe sluchajnogo: dolya sluchajnyh naborov teh zhe nochej nablyudenij, kotorye lozhatsya ne huzhe"""
    w=s.w[i]; f=s.f[i]*zn; ok=w>0; n=np.floor(s.t-.1); U=np.unique(n[ok]); yr=[]
    for u in U:
        j=ok&(n==u); W=w[j]**2; F=(f[j]*W).sum()/W.sum(); E=W.sum()**-.5
        if F>5*E and F>0: yr.append((u,F,E))
    return U,yr
def odin(a):
    f,o,M=a; c=os.path.basename(f)[:-4]
    try:
        s=NV.Kusok(f); d=SU.chit(o)
        if d is None or not s.n or len(d['X'])!=s.n: return None
        P=M.predict_proba(d['X'])[:,1]; gr=d['V']['gr']; nok=d['V']['nok']; V=s.V; ok=(P>.5)&(V['vl']==-1)&(gr<.5); R=dict(c=c,N=s.m['N'],n=int(ok.sum()),p1=[],p0=[],prov=[],greb=[],obr=[],hor=[])
        R['p1']=NV.pereezd(s,ok); 
        for sm in (37.,-41.,71.,-83.): R['p0']+=[(sm,)+tuple([len(NV.pereezd(s,ok,smesh=sm))])]
        for i in np.flatnonzero((P>.6)&(V['vl']==-1)&(gr<.5)&(V['zn']<0)&(nok<=6)):
            q=NV.proval(s,i)
            if q and q['npol']>=2 and q['gl']>.25: R['prov'].append(dict(i=int(i),P=float(P[i]),ra=float(V['ra'][i]),de=float(V['de'][i]),S=float(V['S'][i]),t0=float(V['t0'][i]),t1=float(V['t1'][i]),Tb=V['Tb'][i].astype(float).round(1).tolist(),vmx=float(d['V'].get('fo',np.zeros(s.n))[i]),**q))
        for i in np.flatnonzero((P>.8)&(V['vl']==-1)&(gr<.5)&(V['zn']>0)):
            q=NV.grebenka(s,i)
            if q and q['z']>4: R['greb'].append(dict(i=int(i),P=float(P[i]),ra=float(V['ra'][i]),de=float(V['de'][i]),S=float(V['S'][i]),**q))
            q=NV.obryv(s,i)
            if q and q['rost']/max(q['obr'],.5)>=4: R['obr'].append(dict(i=int(i),P=float(P[i]),ra=float(V['ra'][i]),de=float(V['de'][i]),S=float(V['S'][i]),**q))
        idx=np.flatnonzero((P>.3)&(V['vl']==-1)&(gr<.5))
        if 2<=len(idx)<400: R['hor']=[h+(float(V['ra'][h[0]]),float(V['de'][h[0]]),float(V['ra'][h[1]]),float(V['de'][h[1]])) for h in NV.hory(s,idx,rmin=40) if h[2]>.75]
        return R
    except Exception as e: return dict(c=c,osh=repr(e)[:200])
if __name__=='__main__':
    import multiprocessing as mp
    pap,sud,vyh,np_=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); os.makedirs(vyh,exist_ok=True); M=pickle.load(open(sud+'/sudya.pkl','rb'))['A']; fo=vyh+'/vse.pkl'; G=pickle.load(open(fo,'rb')) if os.path.exists(fo) else {}; Z=[(f,f"{sud}/prz/{os.path.basename(f)}",M) for f in sorted(glob.glob(pap+'/*.npz')) if '.ch.' not in f]; Z=[z for z in Z if os.path.exists(z[1]) and os.path.basename(z[0])[:-4] not in G]; t0=time.time()
    with mp.get_context('fork').Pool(np_) as p:
        for k,r in enumerate(p.imap_unordered(odin,Z,chunksize=2)):
            if r is not None: G[r['c']]=r
            if k%200==199: pickle.dump(G,open(fo+'.ch','wb')); os.replace(fo+'.ch',fo); print(k+1,len(Z),round(time.time()-t0),'s',flush=True)
    pickle.dump(G,open(fo+'.ch','wb')); os.replace(fo+'.ch',fo); print('KONEC',len(G),round(time.time()-t0),'s osh',sum('osh' in r for r in G.values()),flush=True)
