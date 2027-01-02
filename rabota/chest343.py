# N343 chest343.py (novyj fajl, proverka Fable 2.01.2027): chestnye velichiny po gotovym fajlam kuskov (LF, LE, meta, v_*), bez pikselej.
# 1) sezkriv: vosstanovit' blesk po sezonam i cvetam iz ostatkov "bez svoego sezona" (obratit' vychitanie)
# 2) tiho2: "vne okna tiho" bez lozhnoj teni samogo sobytiya
# 3) edinicy: perevod Tb (znachenie stopki v piksele 1") i LF (potok po yadru 7x7) v polnyj potok zvezdy
# 4) koef_S: vo skol'ko raz zavyshena sila okna iz-za obshchego shuma opory
import numpy as np,json
B5='grizy'
def sezony_kadrov(m):
    """nomer sezona kazhdogo kadra po meta['sez'] (nachalo, konec, chislo)"""
    t=np.array([k[0] for k in m['kad']]); s=np.zeros(len(t),int)
    for a,(t0,t1,n) in enumerate(m['sez']): s[(t>=t0-.06)&(t<=t1+.06)]=a
    return s
def _mof(fw,dx,dy,n,be=3.,o=5):
    a=fw/2/np.sqrt(2**(1/be)-1); v=(np.arange(n*o)+.5)/o-n//2-.5; X,Y=np.meshgrid(v,v); return ((1+((X-dx)**2+(Y-dy)**2)/a**2)**-be).reshape(n,o,n,o).mean((1,3))
_KE={}
def edinicy(see,dy=0.,dx=0.):
    """dlya zvezdy polnogo potoka 1 (shirina see v pikselyah 1", sdvig centra dy,dx): (chto pokazhet podgonka yadrom 7x7 + fon v okne 9x9, kak psfkadr/lokalno; skol'ko popadet v central'nyj piksel)"""
    k=(round(float(see)*20),round(float(dy)*5),round(float(dx)*5))
    if k not in _KE:
        fw=max(k[0]/20,.4); I=_mof(fw,k[2]/5,k[1]/5,13); I=I/I.sum(); P=np.zeros((9,9)); q=_mof(fw,0,0,7); P[1:8,1:8]=q/q.sum(); R=I[2:11,2:11]; n=81.; sp,spp,sr,srp=P.sum(),(P*P).sum(),R.sum(),(R*P).sum(); _KE[k]=((n*srp-sp*sr)/(n*spp-sp*sp),float(I[6,6]))
    return _KE[k]
def tb_potok(Tb,b,see,dy=0.,dx=0.):
    """Tb[5] (piksel' stopki) -> polnyj potok postoyannogo istochnika v kazhdom cvete; b, see - cvet i shirina kazhdogo kadra"""
    o=np.full(5,np.nan)
    for c in range(5):
        j=np.flatnonzero(b==c)
        if len(j): o[c]=Tb[c]/np.mean([edinicy(see[i],dy,dx)[1] for i in j])
    return o
def sezkriv(f,w,b,sez,see=None):
    """f,w [N] - ostatok (potok) i obratnaya oshibka kadra; b - cvet; sez - sezon. Vozvrat X[ns,5], E[ns,5] (nan gde net dannyh):
    srednij blesk sezona otnositel'no srednego za vse vremya, s obrashchennym vychitaniem 'vseh prochih sezonov'.
    Ostatok sezona s v cvete c: r_s = x_s - sum_{o!=s} U_o x_o / sum_{o!=s} U_o. Reshaem otnositel'no x (s tochnost'yu do postoyannoj)."""
    ns=int(sez.max())+1; X=np.full((ns,5),np.nan); E=np.full((ns,5),np.nan); ok=w>0; u=np.where(ok,w.astype(float)**2,0.); us=u*(1. if see is None else np.asarray(see,float)**2)
    for c in range(5):
        j=ok&(b==c)
        if not j.any(): continue
        S=np.unique(sez[j]); n=len(S)
        if n<2: continue
        U=np.array([u[j&(sez==s)].sum() for s in S]); Us=np.array([us[j&(sez==s)].sum() for s in S]); r=np.array([(u*f)[j&(sez==s)].sum() for s in S])/U; A=np.eye(n)
        for a in range(n): A[a]-=np.where(np.arange(n)!=a,Us,0.)/(Us.sum()-Us[a])
        x=np.linalg.lstsq(A,r,rcond=1e-9)[0]; x-=(Us*x).sum()/Us.sum(); X[S,c]=x; E[S,c]=1/np.sqrt(U)
    return X,E
def tiho2(X,E,a,dol=.35,por=5.):   # porogi smyagcheny 2.01.2027 po nastoyashchemu nebu: pri .1 i 3.5 prohodit 73 % izvestnyh sverhnovyh, pri .35 i 5 - 91 %; na chistyh bez hozyaina 99 %
    """sobytie v sezone a. Opora = srednee prochih sezonov v kazhdom cvete. Vozvrat slovar': F (potok sezona sobytiya sverh opory, srednee po cvetam s vesami), eF,
    vne (naibol'shee |otklonenie prochego sezona ot opory| v dolyah dopuska max(por*oshibka, dol*|F|); tiho pri vne<1), zo (to zhe v oshibkah), base[5] (opora otnositel'no srednego), D[5] (sezon a minus opora)"""
    ns=X.shape[0]; D=np.full((ns,5),np.nan); V=np.full((ns,5),np.nan); num=den=0.; base=np.full(5,np.nan); Da=np.full(5,np.nan)
    for c in range(5):
        o=[s for s in range(ns) if s!=a and np.isfinite(X[s,c])]
        if not o: continue
        wt=1/E[o,c]**2; base[c]=(X[o,c]*wt).sum()/wt.sum(); eb2=1/wt.sum()
        for s in o: D[s,c]=X[s,c]-base[c]; V[s,c]=max(E[s,c]**2-eb2,1e-12) if len(o)>1 else np.nan
        if np.isfinite(X[a,c]): v=E[a,c]**2+eb2; Da[c]=X[a,c]-base[c]; num+=Da[c]/v; den+=1/v
    F=num/den if den>0 else np.nan; eF=den**-.5 if den>0 else np.nan; vne=0.; zo=0.
    for s in range(ns):
        k=np.isfinite(D[s])&np.isfinite(V[s])
        if s==a or not k.any(): continue
        wt=1/V[s,k]; d=(D[s,k]*wt).sum()/wt.sum(); e=wt.sum()**-.5; vne=max(vne,abs(d)/max(por*e,dol*abs(F) if F==F else 0.,1e-12)); zo=max(zo,abs(d)/e)
    return dict(F=F,eF=eF,vne=vne,zo=zo,base=base,D=Da)
def dva_sezona(X,E,a,dol=.35,por=5.):
    """vspyshka na dva sezona (hvost posle pereryva ili nachalo do nego): sosednij sezon n=a+1 ili a-1 tozhe yarok (>3 oshibok), no slabee sobytiya; opora tol'ko iz OSTAL'NYH sezonov, ih dolzhno byt' ne men'she dvuh, i oni soglasny mezhdu soboj tem zhe pravilom.
    Vozvrat (kod, F, eF, dolya soseda): kod +1 hvost posle, -1 svet do, 0 ne podhodit"""
    ns=X.shape[0]; luch=(0,np.nan,np.nan,np.nan)
    for n in (a+1,a-1):
        if not 0<=n<ns or not np.isfinite(X[n]).any(): continue
        j=[s for s in range(ns) if s!=n and np.isfinite(X[s]).any()]
        if len(j)<3: continue
        Y=np.full_like(X,np.nan); G=np.full_like(E,np.nan); Y[j],G[j]=X[j],E[j]; q=tiho2(Y,G,a,dol,por)
        if not (q['vne']<1 and q['F']==q['F'] and q['F']>0): continue
        k=np.isfinite(X[n])&np.isfinite(q['base'])
        if not k.any(): continue
        wt=1/E[n,k]**2; d=((X[n,k]-q['base'][k])*wt).sum()/wt.sum(); e=wt.sum()**-.5
        if d>3*e and d<q['F'] and (luch[0]==0 or q['vne']<luch[4]): luch=(int(np.sign(n-a)),q['F'],q['eF'],d/q['F'],q['vne'])
    return luch[:4]
def hvosty(z,m,idx,a_,t0=None):
    """dlya strok idx kuska: kody dva_sezona"""
    K=m['kad']; b=np.array([B5.index(k[1]) for k in K]); see=np.array([k[3] for k in K],float)*4/m.get('g',4); sz=sezony_kadrov(m); LF,LE=z['LF'],z['LE']; o=[]
    for i,a in zip(idx,a_):
        f=np.nan_to_num(LF[i].astype(np.float64),posinf=0,neginf=0); w=np.nan_to_num(LE[i].astype(np.float64),posinf=0); X,E=sezkriv(f,w,b,sz,see); o.append(dva_sezona(X,E,int(a)))
    return o
def koef_S(w,b,sez,win):
    """vo skol'ko raz nado umen'shit' silu okna S=sum(f w^2)/sqrt(sum w^2): kadry odnogo sezona i cveta delyat obshchij shum opory q.
    e_i^2=1/w_i^2=v_i+q_s; 1/q_s=sum po prochim sezonam togo zhe cveta 1/v_k. Vozvrat mnozhitel' <=1."""
    ok=w>0; e2=np.where(ok,1/np.maximum(w.astype(float),1e-12)**2,np.inf); v=e2.copy(); q=np.zeros(len(w)); var=0.; s0=0.
    for c in range(5):
        j=ok&(b==c)
        if not j.any(): continue
        S=np.unique(sez[j])
        for it in range(4):
            T=np.array([(1/v[j&(sez==s)]).sum() for s in S]); tot=T.sum()
            for s,ts in zip(S,T): k=j&(sez==s); q[k]=1/max(tot-ts,1e-30) if tot-ts>0 else 0.; v[k]=np.maximum(e2[k]-q[k],.25*e2[k])
        for s in S:
            k=j&(sez==s)&win
            if k.any(): a=(w[k].astype(float)**2); var+=a.sum()+q[k][0]*(a.sum()**2-(a**2).sum()); s0+=a.sum()
    return float(np.sqrt(s0/var)) if var>0 else 1.
def dlya_kuska(z,m,V):
    """kolonki dlya sud343: tih2 (1 = prochie sezony soglasny mezhdu soboj), vne2, Fs (potok sezona sverh opory), kS (mnozhitel' chestnoj sily <=1), Tf[n,5] (Tb v edinicah polnogo potoka),
    gl (dolya ischeznuvshego sveta: 1 = zvezda propala celikom na sezon; otricatel'noe = pribavka v dolyah postoyannogo bleska; nan, esli postoyannogo sveta net)"""
    n=len(V.get('y',[])); K=m['kad']; t=np.array([k[0] for k in K]); b=np.array([B5.index(k[1]) for k in K]); see=np.array([k[3] for k in K],float)*4/m.get('g',4); sz=sezony_kadrov(m); f=np.nan_to_num(z['LF'].astype(np.float64),posinf=0,neginf=0); w=np.nan_to_num(z['LE'].astype(np.float64),posinf=0); o=dict(tih2=np.zeros(n,np.int8),vne2=np.zeros(n,np.float32),Fs=np.zeros(n,np.float32),kS=np.ones(n,np.float32),Tf=np.zeros((n,5),np.float32),gl=np.full(n,np.nan,np.float32))
    for i in range(n):
        X,E=sezkriv(f[i],w[i],b,sz,see); a=int(V['a'][i]); q=tiho2(X,E,a); win=(t>=V['t0'][i]-.01)&(t<=V['t1'][i]+.01); o['tih2'][i]=q['vne']<1; o['vne2'][i]=min(q['vne'],999.); o['Fs'][i]=np.nan_to_num(q['F']); o['kS'][i]=koef_S(w[i],b,sz,win); dy,dx=float(V['dy'][i]),float(V['dx'][i]); Tf=tb_potok(V['Tb'][i].astype(float),b,see,dy,dx); o['Tf'][i]=np.nan_to_num(Tf); num=den=0.
        for c in range(5):
            j=(b==c)&(w[i]>0)
            if not j.any() or not np.isfinite(q['D'][c]): continue
            kp=np.mean([edinicy(see[k_],dy,dx)[0] for k_ in np.flatnonzero(j)]); ur=Tf[c]+q['base'][c]/kp; e=E[a,c]/kp
            if not ur>5*e: continue
            g=-(q['D'][c]/kp)/ur; s2=(e/ur)**2+.05**2; num+=g/s2; den+=1/s2
        if den>0: o['gl'][i]=num/den
    return o
def razbieniya(ns,mmin=2):
    """vse razbieniya sezonov na dve gruppy, v kazhdoj ne men'she mmin sezonov. (maska gruppy G, stupen'ka li eto: G = vse sezony nachinaya s nekotorogo)"""
    o=[]
    for k in range(1,2**(ns-1)):          # sezon ns-1 vsegda v gruppe G: kazhdoe razbienie odin raz
        g=np.array([(k>>s)&1 for s in range(ns-1)]+[1],bool)
        if g.sum()<mmin or (~g).sum()<mmin: continue
        c=int(np.argmax(g)); o.append((g,bool(g[c:].all() and not g[:c].any())))
    return o
def dva_urovnya(f,w,b,sez,see,Tf,g,pol=.08):
    """podgonka 'dva urovnya': v sezonah gruppy g blesk L+D, v prochih L (svoi L, D v kazhdom cvete). Uchityvaet vychitanie prochih sezonov i to, chto men'shaya gruppa mogla byt' vybroshena iz opory (k=0) ili net (k=1).
    K oshibke sezona dobavlena dolya pol ot bol'shego iz urovnej (raznaya rezkost' kadrov, kalibrovka). Vozvrat: chi2, chi2 bez izmenenij, chislo tochek, po cvetam [(cvet, L, D, oshibka D, k)]"""
    ok=w>0; u=np.where(ok,w.astype(float)**2,0.); us=u*np.asarray(see,float)**2; c2=c0=0.; n=0; P=[]
    for c in range(5):
        j=ok&(b==c)
        if not j.any(): continue
        S=np.unique(sez[j]); gs=g[S]
        if gs.all() or not gs.any() or len(S)<2: continue
        U=np.array([u[j&(sez==s)].sum() for s in S]); Us=np.array([us[j&(sez==s)].sum() for s in S]); r=np.array([(u*f)[j&(sez==s)].sum() for s in S])/U; T0=max(Tf[c] if Tf[c]==Tf[c] else 0.,0.); men=gs if Us[gs].sum()<Us[~gs].sum() else ~gs; best=None
        for k in (1.,.5,0.):
            ka=np.where(men,k,1.)*Us; h=np.zeros(len(S)); good=np.ones(len(S),bool)
            for a in range(len(S)):
                d=ka.sum()-ka[a]
                if d<=0: good[a]=False; continue
                h[a]=gs[a]-((ka*gs).sum()-ka[a]*gs[a])/d
            D=0.
            for it in range(2):
                e2=1/U+(pol*max(T0,abs(D)))**2; den=(h[good]**2/e2[good]).sum()
                if den<=0: break
                D=(r[good]*h[good]/e2[good]).sum()/den
            if den<=0: continue
            x=((r[good]-D*h[good])**2/e2[good]).sum(); L=T0-D*(ka*gs).sum()/ka.sum()
            if best is None or x<best[0]-1e-9: best=(x,(r[good]**2/e2[good]).sum(),int(good.sum()),(c,float(L),float(D),float(den**-.5),k))
        if best: c2+=best[0]; c0+=best[1]; n+=best[2]; P.append(best[3])
    return c2,c0,n,P
