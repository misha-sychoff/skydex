# N343 nev2_343.py : tri novye proverki "nevozmozhnogo" po gotovym fajlam kuskov (LF, LE, v_*, n_*, M_*). Fable, 2.01.2027.
# python3 nev2_343.py karta sud vyhod <processov> [ispyt]      ('ispyt' - brat' i podsadki, dlya ispytanij; bez sud'i rabotaet tozhe)
# Nuzhny ryadom: chest343.py, nebo343.py (+snm.xz) dlya spiska izvestnyh vspyshek. Vyhod: vyhod/vse2.pkl i svodka v konce.
#
# PRAVILA (zapisany do pervogo zapuska na nastoyashchih dannyh, 2.01.2027; ne menyat' posle vzglyada na rezul'tat):
# 1 NAVSEGDA. Mesto kandidata (S>=9, lyuboj znak; esli est' sud'ya, P>=.1). Blesk po sezonam vosstanovlen iz ostatkov (chest343).
#   Perebirayutsya vse razbieniya sezonov na dve gruppy (v kazhdoj >=2 sezona). Luchshee razbienie prinyato, esli:
#   dchi2 = chi2(bez izmenenij) - chi2(dva urovnya) >= 60; dva urovnya ob'yasnyayut ne menee 0.8 vsego chi2; vtoroe po kachestvu razbienie huzhe ne menee chem na 16;
#   v kazhdoj gruppe kadry ne menee chem v 2 nochi i 2 polozheniyah kamery; izmenenie vidno (D > 5 oshibok) ne menee chem v 2 cvetah, znak odin.
#   'nol' = nizhnij uroven' < 0.2 verhnego ne menee chem v 2 cvetah i ni v odnom znachimom cvete ne vyshe 0.4. Eto tol'ko podskazka: na yarkih zvezdah vychitanie s 12 slagaemymi
#   s'edaet chast' stupen'ki (v ispytanii do 40 %), poetomu 'do nulya ili net' reshaet lupa po syrym kadram.
#   Esli luchshee razbienie - stupen'ka vo vremeni (vse rannie sezony odin uroven', vse pozdnie drugoj): 'propala' ili 'poyavilas'.
#   Inache 'kontrol' (poryadok sezonov peremeshan: priroda i pribor tak delayut ne rezhe, chem stupen'ku). Ozhidaemoe chislo sluchajnyh stupenek =
#   chislo 'kontrol' * (chislo stupenchatyh razbienij / chislo prochih) dlya togo zhe chisla sezonov (5 sezonov: 2/8; 4: 1/2; 6: 3/22).
#   Chto eshche proverit' u najdennogo: sobstvennoe dvizhenie (Gaia) i sosed protivopolozhnogo znaka (pole 'sosed', pikseli) - zvezda mogla pereehat'.
# 2 DO SVERHNOVOJ / DVAZHDY. Mesto izvestnoj vspyshki (M_*). Sezon, celikom lezhashchij ran'she chem za 300 sut do otkrytiya ('do') ili pozzhe 500 sut posle ('posle').
#   Blesk sezona sverh opory (mediana prochih sezonov, krome sezona samoj vspyshki ot -100 do +400 sut; pri dvuh sezonah - srednee) >= 6 oshibok (s popravkoj na obshchij shum opory),
#   ne menee 2 nochej po >2.5 i 2 polozhenij kamery po >2.5, opora ne menee chem iz 2 sezonov. Kontrol': to zhe pravilo dlya otricatel'nogo znaka
#   (prirode nechem sdelat' proval na meste budushchej sverhnovoj; shum i yadra galaktik dayut oba znaka porovnu). Ozhidaemoe sluchajnyh = chislo kontrol'nyh.
#   Minus na meste, gde v drugom sezone najden plyus, - sled vychitaniya ('ten''), v kontrol' ne schitaetsya.
# 3 BLIZNECY. Dva polozhitel'nyh sobytiya odnogo sezona na rasstoyanii 2.5-12 pikselej (sekund), okna perekryvayutsya ne menee chem na 0.6,
#   oba S>=9 (P>=.3 pri sud'e), potoki ne menee chem v 2 cvetah s tochnost'yu luchshe 25 %, otnoshenie potokov odno vo vseh cvetah (chi2/st.sv. < 3, dobavka 7 %),
#   otnoshenie ot 0.1 do 10. To zhe dlya vspyshek odnoj nochi (n_*): ta zhe noch', 2.5-12 pikselej, obe na pustom meste (T<5), v prochee vremya i v sosednie 15 sut tam nichego (|fo|<3so, |fb|<3sb), F>5sF. Kontrol': vtoroj spisok sdvinut na (37,37), (-41,-41), (71,71), (-83,-83) pikselej;
#   ozhidaemoe sluchajnyh = srednee po chetyrem sdvigam. Priroda: tol'ko linzirovannye sverhnovye i kvazary (redkost').
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,glob,time,pickle,numpy as np,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,'/content/nb3')
import chest343 as CH
from scipy.spatial import cKDTree
B5='grizy'; SDV=(37.,-41.,71.,-83.); ISP=False; SN=None
def sn_mjd():
    """nomer stroki obshchego spiska -> MJD otkrytiya; None, esli spiska net"""
    global SN
    if SN is None:
        try:
            if os.environ.get('NEV2_SN'): SN=pickle.load(open(os.environ['NEV2_SN'],'rb'))   # dlya ispytanij: svoj slovar' nomer -> MJD
            else: import nebo343 as NB; q=NB.snt(); SN=dict(zip(q[3].astype(int).tolist(),q[2].tolist()))
        except Exception as e: SN={}; print('spiska izvestnyh vspyshek net:',repr(e)[:100],flush=True)
    return SN
class Kusok:
    def __init__(s,f):
        z=np.load(f,allow_pickle=False); s.z=z; s.m=json.loads(str(z['meta'])); m=s.m; s.V={k[2:]:z[k] for k in z.files if k.startswith('v_')}; s.W={k[2:]:z[k] for k in z.files if k.startswith('n_')}; K=m['kad']; s.t=np.array([k[0] for k in K]); s.b=np.array([B5.index(k[1]) for k in K]); s.g=np.array([hash(str(k[2]))%100000 if not isinstance(k[2],(int,float)) else int(k[2]) for k in K]); s.see=np.array([k[3] for k in K],float)*4/m.get('g',4); s.sz=CH.sezony_kadrov(m); s.ns=len(m['sez']); s.n=len(s.V.get('y',[])); s.noch=np.floor(s.t-.1).astype(int)
        s.f=np.nan_to_num(z['LF'].astype(np.float64),posinf=0,neginf=0) if s.n else np.zeros((0,len(K))); s.w=np.nan_to_num(z['LE'].astype(np.float64),posinf=0) if s.n else np.zeros((0,len(K)))
def nochi_pol(s,w,k):
    j=k&(w>0); return len(set(s.noch[j])),len(set(s.g[j]))
# ---------------- 1 navsegda
def navsegda(s,P=None):
    V=s.V; o=[]
    if not s.n or s.ns<4: return o,0
    ok=(V['S']>=9)&((V['vl']<0)|ISP)
    if P is not None: ok&=P>=.1
    I=np.flatnonzero(ok); I=I[np.argsort(-V['S'][I])]; vz=[]; RB=CH.razbieniya(s.ns); nst=sum(r[1] for r in RB)
    for i in I:
        if any(abs(V['y'][i]-a)<2.1 and abs(V['x'][i]-b)<2.1 for a,b in vz): continue
        vz.append((V['y'][i],V['x'][i])); f,w=s.f[i],s.w[i]; Tf=CH.tb_potok(V['Tb'][i].astype(float),s.b,s.see,float(V['dy'][i]),float(V['dx'][i])); R=[]
        for g,st in RB:
            c2,c0,n,PP=CH.dva_urovnya(f,w,s.b,s.sz,s.see,Tf,g)
            if n: R.append((c2,c0,n,PP,g,st))
        if len(R)<2: continue
        R.sort(key=lambda r:r[0]); c2,c0,n,PP,g,st=R[0]
        if c0-c2<60 or c0-c2<.8*c0 or R[1][0]-c2<16: continue
        gk=g[s.sz]; a=nochi_pol(s,w,gk); b_=nochi_pol(s,w,~gk)
        if min(a)<2 or min(b_)<2: continue
        zn=[p for p in PP if abs(p[2])>5*p[3]]
        if len(zn)<2 or len({np.sign(p[2]) for p in zn})>1: continue
        D=float(np.sign(zn[0][2])); lo=[(min(p[1],p[1]+p[2]),max(p[1],p[1]+p[2]),p[3]) for p in zn]; nn=sum(l<.2*h for l,h,e in lo); pr=sum(l>.4*h for l,h,e in lo if h>8*e); pozd_nizko=(D<0)   # G = pozdnie sezony (v stupen'ke); D<0 - pozdnie nizhe
        vid=('propala' if pozd_nizko else 'poyavilas') if st else 'kontrol'
        o.append(dict(c=s.m['nm'][:-4],i=int(i),vid=vid,nol=bool(nn>=2 and pr==0),ra=float(V['ra'][i]),de=float(V['de'][i]),y=float(V['y'][i]),x=float(V['x'][i]),S=float(V['S'][i]),zn=int(V['zn'][i]),dchi=float(c0-c2),chi=float(c2/max(n,1)),zapas=float(R[1][0]-c2),gruppa=''.join('1' if q else '0' for q in g),znakD=D,cveta=[(B5[p[0]],round(p[1],1),round(p[2],1),round(p[3],2),p[4]) for p in PP],Tf=np.round(Tf,1).tolist(),vl=int(V['vl'][i])))
    for r in o:   # sosed protivopolozhnogo znaka izmeneniya: zvezda pereehala?
        d=[np.hypot(r['y']-q['y'],r['x']-q['x']) for q in o if q is not r and q['znakD']!=r['znakD'] and q['vid']!='kontrol']; r['sosed']=float(min(d)) if d else 999.
    return o,nst/max(len(RB)-nst,1)
# ---------------- 2 do sverhnovoj / dvazhdy
def do_sn(s):
    z=s.z; o=[]; nt=0
    if 'M_j' not in z.files or 'M_f' not in z.files or not len(z['M_j']): return o,nt
    D=sn_mjd(); F=np.nan_to_num(z['M_f'].astype(np.float64),posinf=0,neginf=0); W=np.nan_to_num(z['M_w'].astype(np.float64),posinf=0); sezt=[(a[0],a[1]) for a in s.m['sez']]
    for i,j in enumerate(z['M_j']):
        m=D.get(int(j))
        if m is None: continue
        f,w=F[i],W[i]; X,E=CH.sezkriv(f,w,s.b,s.sz,s.see); svoj=np.array([(t1>m-100) and (t0<m+400) for t0,t1 in sezt])
        for a,(t0,t1) in enumerate(sezt):
            kuda='do' if t1<m-300 else 'posle' if t0>m+500 else None
            if kuda is None or svoj[a]: continue
            num=den=0.; nb=0
            for c in range(5):
                op=[q for q in range(s.ns) if q!=a and not svoj[q] and np.isfinite(X[q,c])]
                if len(op)<2 or not np.isfinite(X[a,c]): continue
                wt=1/E[op,c]**2; base=float(np.median(X[op,c])) if len(op)>=3 else (X[op,c]*wt).sum()/wt.sum(); v=E[a,c]**2+(1.57 if len(op)>=3 else 1.)/wt.sum(); num+=(X[a,c]-base)/v; den+=1/v; nb+=1
            if not nb: continue
            nt+=1; k=s.sz==a; kS=CH.koef_S(w,s.b,s.sz,k); Fz=num/den; zz=Fz*np.sqrt(den)*kS
            if abs(zz)<6: continue
            sg=np.sign(zz); nn=set(); pp=set()
            for u in set(s.noch[k&(w>0)]):
                q=k&(w>0)&(s.noch==u); zq=(sg*f[q]*w[q]**2).sum()/np.sqrt((w[q]**2).sum())
                if zq>2.5: nn.add(u)
            for u in set(s.g[k&(w>0)]):
                q=k&(w>0)&(s.g==u); zq=(sg*f[q]*w[q]**2).sum()/np.sqrt((w[q]**2).sum())
                if zq>2.5: pp.add(u)
            if len(nn)<2 or len(pp)<2: continue
            o.append(dict(c=s.m['nm'][:-4],nom=int(j),mjd_otkr=float(m),kuda=kuda,znak=int(sg),z=float(zz),F=float(Fz),sezon=a,t0=float(t0),t1=float(t1),let_do=float((m-t1)/365.25),T=float(z['M_T'][i]) if 'M_T' in z.files else np.nan,nochej=len(nn),polozh=len(pp),y=float(z['M_y'][i]),x=float(z['M_x'][i])))
    for r in o: r['ten']=bool(r['znak']<0 and any(q['nom']==r['nom'] and q['znak']>0 for q in o))   # minus ryadom s nastoyashchim plyusom na tom zhe meste - sled vychitaniya, v kontrol' ne idet
    return o,nt
# ---------------- 3 bliznecy
def cveta(s,i):
    k=(s.t>=s.V['t0'][i]-.01)&(s.t<=s.V['t1'][i]+.01)&(s.w[i]>0); F=np.full(5,np.nan); E=np.full(5,np.inf)
    for c in range(5):
        j=k&(s.b==c)
        if j.any(): w2=s.w[i,j]**2; F[c]=(s.f[i,j]*w2).sum()/w2.sum(); E[c]=w2.sum()**-.5
    return F,E
def pary(y,x,r0,r1,sm=0.):
    if len(y)<2: return []
    T=cKDTree(np.c_[y+sm,x+sm]); o=[]
    for i in range(len(y)):
        for j in T.query_ball_point([y[i],x[i]],r1):
            if (sm==0. and j<=i) or j==i: continue
            if np.hypot(y[j]+sm-y[i],x[j]+sm-x[i])>=r0: o.append((i,j))
    return o
def bliznecy(s,P=None):
    V=s.V; R=dict(p=[],p0=[0]*4,n=[],n0=[0]*4,ns=0,nn=0)
    if s.n:
        ok=(V['S']>=9)&(V['zn']>0)&((V['vl']<0)|ISP)
        if P is not None: ok&=P>=.3
        I=np.flatnonzero(ok); R['ns']=len(I); C={}
        def prov(i,j):
            i,j=I[i],I[j]
            if V['a'][i]!=V['a'][j]: return None
            a,b=max(V['t0'][i],V['t0'][j]),min(V['t1'][i],V['t1'][j]); u=max(V['t1'][i],V['t1'][j])-min(V['t0'][i],V['t0'][j])
            if b-a<.6*u: return None
            for q in (i,j):
                if q not in C: C[q]=cveta(s,q)
            (F1,E1),(F2,E2)=C[i],C[j]; k=np.isfinite(F1)&np.isfinite(F2)&(F1>4*E1)&(F2>4*E2)
            if k.sum()<2: return None
            q=(F1[k]*F2[k]).sum()/(F2[k]**2).sum()
            for _ in range(3): v=E1[k]**2+(q*E2[k])**2+(.07*F1[k])**2+(.07*q*F2[k])**2; q=(F1[k]*F2[k]/v).sum()/(F2[k]**2/v).sum()
            c2=((F1[k]-q*F2[k])**2/v).sum()/(k.sum()-1)
            if c2>=3 or not .1<q<10: return None
            return dict(c=s.m['nm'][:-4],i=int(i),j=int(j),r=float(np.hypot(V['y'][i]-V['y'][j],V['x'][i]-V['x'][j])),otn=float(q),c2=float(c2),npol=int(k.sum()),ra=float(V['ra'][i]),de=float(V['de'][i]),ra2=float(V['ra'][j]),de2=float(V['de'][j]),S1=float(V['S'][i]),S2=float(V['S'][j]),T1=float(V['T'][i]),T2=float(V['T'][j]),t0=float(a),t1=float(b),pusto=bool(V['T'][i]<5 and V['T'][j]<5))
        R['p']=[q for q in (prov(i,j) for i,j in pary(V['y'][I],V['x'][I],2.5,12.)) if q]
        for n_,sm in enumerate(SDV): R['p0'][n_]=sum(prov(i,j) is not None for i,j in pary(V['y'][I],V['x'][I],2.5,12.,sm))/2.
    W=s.W
    if len(W.get('y',[])):
        ok=((W['vl']<0)|ISP)&(W['S']>=8.5)&(W['T']<5)&(np.abs(W['fo'])<3*W['so'])&(np.abs(W['fb'])<3*W['sb'])&(W['F']>5*W['sF']); J=np.flatnonzero(ok); R['nn']=len(J); tn=np.floor(W['t'][J]-.1)
        def provn(i,j):
            if tn[i]!=tn[j]: return None
            i,j=J[i],J[j]; return dict(c=s.m['nm'][:-4],i=int(i),j=int(j),t=float(W['t'][i]),r=float(np.hypot(W['y'][i]-W['y'][j],W['x'][i]-W['x'][j])),F1=float(W['F'][i]),F2=float(W['F'][j]),ra=float(W['ra'][i]),de=float(W['de'][i]),ra2=float(W['ra'][j]),de2=float(W['de'][j]),T1=float(W['T'][i]),T2=float(W['T'][j]),pusto=bool(W['T'][i]<5 and W['T'][j]<5),nv=float(W['nv'][i]))
        R['n']=[q for q in (provn(i,j) for i,j in pary(W['y'][J],W['x'][J],2.5,12.)) if q]
        for n_,sm in enumerate(SDV): R['n0'][n_]=sum(provn(i,j) is not None for i,j in pary(W['y'][J],W['x'][J],2.5,12.,sm))/2.
    return R
def odin(a):
    f,o,M=a; c=os.path.basename(f)[:-4]
    try:
        s=Kusok(f); P=None
        if M is not None and o and os.path.exists(o) and s.n:
            try:
                z=np.load(o)
                if 'X' in z.files and len(z['X'])==s.n: P=M.predict_proba(z['X'])[:,1]
            except Exception: P=None
        nav,dol=navsegda(s,P); ds,nt=do_sn(s); bl=bliznecy(s,P); return dict(c=c,ns=s.ns,N=s.m['N'],sud=P is not None,nav=nav,dol=dol,sn=ds,nt=nt,bl=bl)
    except Exception as e:
        import traceback; return dict(c=c,osh=repr(e)[:200]+' | '+traceback.format_exc()[-300:])
def svodka(G):
    R=[r for r in G.values() if 'osh' not in r]; print('kuskov',len(G),'s oshibkoj',len(G)-len(R))
    nav=[x for r in R for x in r['nav']]; st=[x for x in nav if x['vid']!='kontrol']; ko=[x for x in nav if x['vid']=='kontrol']
    ozh=sum(sum(x['vid']=='kontrol' for x in r['nav'])*r['dol'] for r in R); ozh0=sum(sum(x['vid']=='kontrol' and x['nol'] for x in r['nav'])*r['dol'] for r in R)
    print(f"1 NAVSEGDA: stupenek {len(st)} (propala {sum(x['vid']=='propala' for x in st)}, poyavilas {sum(x['vid']=='poyavilas' for x in st)}); iz nih do nulya: {sum(x['nol'] for x in st)}; kontrol'nyh (peremeshannyj poryadok) {len(ko)}, do nulya {sum(x['nol'] for x in ko)}; ozhidaemo sluchajnyh stupenek {ozh:.2f}, do nulya {ozh0:.2f}; s sosedom protivopolozhnogo znaka blizhe 15 pikselej: {sum(x['sosed']<15 for x in st)}")
    sn=[x for r in R for x in r['sn']]; nt=sum(r['nt'] for r in R)
    for kuda in ('do','posle'): print(f"2 {'DO SVERHNOVOJ' if kuda=='do' else 'POSLE (DVAZHDY)'}: provereno par mesto-sezon (oba vida) {nt}; znak plyus {sum(x['kuda']==kuda and x['znak']>0 for x in sn)}; kontrol' (znak minus, bez tenej nastoyashchih plyusov) {sum(x['kuda']==kuda and x['znak']<0 and not x['ten'] for x in sn)}; tenej {sum(x['kuda']==kuda and x['ten'] for x in sn)}")
    p=[x for r in R for x in r['bl']['p']]; n=[x for r in R for x in r['bl']['n']]
    print(f"3 BLIZNECY: sezonnyh par {len(p)} (na pustom meste {sum(x['pusto'] for x in p)}), ozhidaemo sluchajnyh {sum(sum(r['bl']['p0']) for r in R)/4:.2f}; nochnyh par {len(n)} (na pustom {sum(x['pusto'] for x in n)}), ozhidaemo sluchajnyh {sum(sum(r['bl']['n0']) for r in R)/4:.2f}")
if __name__=='__main__':
    import multiprocessing as mp
    pap,sud,vyh,np_=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); ISP=len(sys.argv)>5 and sys.argv[5]=='ispyt'; os.makedirs(vyh,exist_ok=True); M=None
    try: M=pickle.load(open(sud+'/sudya.pkl','rb'))['A']
    except Exception: print('sud\'i net: rabotayu po S i forme iz samih fajlov',flush=True)
    fo=vyh+'/vse2.pkl'; G=pickle.load(open(fo,'rb')) if os.path.exists(fo) else {}; Z=[(f,f"{sud}/prz/{os.path.basename(f)}",M) for f in sorted(glob.glob(pap+'/*.npz')) if '.ch.' not in f]; Z=[z for z in Z if os.path.basename(z[0])[:-4] not in G]; t0=time.time(); sn_mjd()
    with mp.get_context('fork').Pool(np_) as p:
        for k,r in enumerate(p.imap_unordered(odin,Z,chunksize=2)):
            if r is not None: G[r['c']]=r
            if k%200==199: pickle.dump(G,open(fo+'.ch','wb')); os.replace(fo+'.ch',fo); print(k+1,len(Z),round(time.time()-t0),'s',flush=True)
    pickle.dump(G,open(fo+'.ch','wb')); os.replace(fo+'.ch',fo); print('KONEC',len(G),round(time.time()-t0),'s osh',sum('osh' in r for r in G.values()),flush=True); svodka(G)
