# PRAVKA Fable 2.01.2027: (1) novye kolonki tih2, vne2, Fs, kS, gl, Tf iz chest343 (ten' sobytiya v prochih sezonah bol'she ne schitaetsya svetom vne okna; Tb v edinicah potoka; chestnaya sila); (2) kuski s podsadkami ocenivaet sud'ya, kotoryj ih ne videl (skladki), inache nastoyashchie sobytiya v kazhdom desyatom kuske vyucheny kak 'lozhnye'; (3) v spisok kandidatov idut tol'ko stroki vl==-1: teni podsadok (vl==-2) bol'she ne vydayutsya za nastoyashchee nebo; (4) starye fajly prz bez novyh kolonok ne lomayut prohod. Posle zameny steret' sud/prz i sud/sudya.pkl.
# N343 sud343.py : priznaki i sud'ya dlya gotovyh kuskov karty. python3 sud343.py <papka karty> <papka vyhoda> <processov> [povtoryat' kazhdye N minut]
# uchitel' - podsadki (kazhdyj desyatyj kusok), sud'ya proveryaetsya na kuskah, kotoryh ne videl
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,glob,time,pickle,warnings,numpy as np,pandas as pd; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import prizn343 as PZ, chest343 as CH
DOP=['tih2','vne2','Fs','kS','gl']
KOL=['gr','nok','ra','de','y','x','S','Su','cn','mn','n','z3','cc','hi','hi0','dy','dx','fl','F','Ft','fo','so','T','Ty','pik','zn','a','t0','t1','vl']
NK=['ra','de','y','x','S','mz','cc','hi','hi0','dy','dx','fl','n','nv','F','sF','fo','so','fb','sb','fg','sg','fc','sc','zmx','zmn','T','Ty','ng','t','vl']
def nprizn(W):
    e=lambda a,b: np.clip(W[a]/np.maximum(W[b],1e-9),-99,999); p=np.nan_to_num(W['p'][:,:4]); w=np.nan_to_num(W['e'][:,:4]); mx=np.where(w>0,p,-1e9).max(1); mn=np.where(w>0,p,1e9).min(1); nz=(w>0).sum(1); T=np.nan_to_num(W['Tb'])
    return np.stack([W['S'],W['mz'],W['cc'],W['hi'],W['hi0'],W['dy'],W['dx'],W['fl'],W['n'],W['nv'],e('F','sF'),e('fo','so'),e('fb','sb'),e('fg','sg'),e('fc','sc'),np.clip(W['zmx'],-50,99),np.clip(W['zmn'],-99,50),W['T'],W['Ty'],W['ng'],mn/np.maximum(mx,1e-6),nz,np.log10(np.maximum(W['F'],1e-3)),W['fo']/np.maximum(W['F'],1e-6),W['fb']/np.maximum(W['F'],1e-6),(W['sg']<W['F']/3).astype(float),(W['sc']<W['F']/3).astype(float),W['F']/np.maximum(T.max(1),.05*np.maximum(W['F'],1e-6)),W['hi0']/np.maximum(W['hi'],.1)],1).astype(np.float32)
def gryaz(z,m,V):
    """gryaznye nochi: skol'ko vspyshek odnoj nochi bylo v etom kuske v te zhe nochi, i skol'ko kandidatov delyat to zhe okno"""
    K=m['kad']; mj=np.array([k[0] for k in K]); nv=np.zeros(len(K))
    for t,_,n in m.get('nn',[]): nv[(mj>t-.02)&(mj<t+.6)]=n
    f=np.nan_to_num(z['LF'].astype(np.float64),posinf=6e4,neginf=-6e4)*V['zn'][:,None]; w=z['LE'].astype(np.float64); win=(mj[None]>=V['t0'][:,None]-.01)&(mj[None]<=V['t1'][:,None]+.01); q=np.where(win,np.clip(f*w,0,30),0.)**2; sq=np.maximum(q.sum(1),1e-9); g=(q*np.log10(1+nv)[None]).sum(1)/sq; g30=(q*(nv>40)[None]).sum(1)/sq; mx=(win*nv[None]).max(1)
    import collections
    kl=list(zip(np.round(V['t0']).astype(int),np.round(V['t1']).astype(int),V['zn'].astype(int))); C=collections.Counter(k for k,v in zip(kl,V['vl']) if v<0); n=np.array([C[k] for k in kl]); return np.stack([g,g30,np.log10(1+mx),np.log10(1+n)],1)
def odin(a):
    f,o=a; c=os.path.basename(f)[:-4]
    try:
        z=np.load(f)
        if 'meta' not in z.files: np.savez(o,pusto=1); return c,0
        m,V,X,im=PZ.prizn(z); W={k[2:]:z[k] for k in z.files if k.startswith('n_')}; n=len(V.get('y',[])); D={k:np.asarray(V[k]) for k in KOL if k in V} if n else {}; E={k:np.asarray(W[k]) for k in NK if k in W} if len(W.get('y',[])) else {}
        if n:
            G=gryaz(z,m,V); X=np.hstack([X,np.log10(np.maximum(V['Su'],1))[:,None],G]).astype(np.float32); D['Tb']=V['Tb']; D['gr']=G[:,1]; D['nok']=10**G[:,3]-1
            try: D.update(CH.dlya_kuska(z,m,V))
            except Exception as e: D['osh_ch']=np.array(repr(e)[:100])
        np.savez_compressed(o+'.ch.npz',X=X if n else np.zeros((0,1),np.float32),Xn=nprizn(W) if E else np.zeros((0,1),np.float32),pods=len(m['L'])>0,im=json.dumps(im),N=m['N'],**{'v_'+k:v for k,v in D.items()},**{'n_'+k:v for k,v in E.items()}); os.replace(o+'.ch.npz',o); return c,n
    except Exception as e: np.savez(o,osh=repr(e)[:200]); return c,repr(e)[:80]
def chit(o):
    z=np.load(o)
    if 'X' not in z.files: return None
    return dict(c=os.path.basename(o)[:-4],X=z['X'],Xn=z['Xn'],pods=bool(z['pods']),V={k[2:]:z[k] for k in z.files if k.startswith('v_')},W={k[2:]:z[k] for k in z.files if k.startswith('n_')})
def uchit(X,y,cel,it,nk=4,skl=False):
    from sklearn.ensemble import HistGradientBoostingClassifier as HG
    f=lambda a,b: HG(max_iter=it,learning_rate=.07,max_leaf_nodes=24,l2_regularization=2.,min_samples_leaf=30).fit(a,b,sample_weight=np.where(b,np.sqrt(max((~b).sum(),1)/max(b.sum(),1)),1.)); P=np.zeros(len(y))
    Fk=[]
    for k in range(nk): te=cel%nk==k; mk=f(X[~te],y[~te]); Fk.append(mk); P[te]=mk.predict_proba(X[te])[:,1] if te.any() else 0
    return (f(X,y),P,Fk) if skl else (f(X,y),P)
def prohod(pap,vyh,np_):
    import multiprocessing as mp
    os.makedirs(vyh+'/prz',exist_ok=True); F=[f for f in sorted(glob.glob(pap+'/*.npz')) if '.ch.' not in f]; Z=[(f,f"{vyh}/prz/{os.path.basename(f)}") for f in F]; Z=[a for a in Z if not os.path.exists(a[1])]; t0=time.time(); pl=0
    if Z:
        with mp.get_context('fork').Pool(np_) as p:
            for c,n in p.imap_unordered(odin,Z,chunksize=4): pl+=isinstance(n,str)
    G=sorted(glob.glob(vyh+'/prz/*.npz')); t1=time.time(); D=[]; 
    for g in G:
        try: d=chit(g)
        except Exception: continue
        if d is not None and len(d['V'].get('y',[])): D.append(d)
    P=[d for d in D if d['pods']]; print(time.strftime('%H:%M:%S',time.gmtime()),'kuskov',len(D),'novyh',len(Z),'plohih',pl,'s podsadkami',len(P),'priznaki s',round(t1-t0),flush=True)
    if len(P)<8: return
    mf=vyh+'/sudya.pkl'; M=pickle.load(open(mf,'rb')) if os.path.exists(mf) else None
    if M is None or len(P)>=1.3*M['np']:
        cel=np.concatenate([np.full(len(d['X']),i) for i,d in enumerate(P)]); X=np.concatenate([d['X'] for d in P]); vl=np.concatenate([d['V']['vl'] for d in P]); ok=vl!=-2; A,Pa,Af=uchit(X[ok],(vl>=0)[ok],cel[ok],250,skl=True)
        R=[d for d in P if len(d['Xn'])]; ce=np.concatenate([np.full(len(d['Xn']),i) for i,d in enumerate(R)]); Xn=np.concatenate([d['Xn'] for d in R]); vn=np.concatenate([d['W']['vl'] for d in R]); B,Pb,Bf=uchit(Xn,vn>=0,ce,200,skl=True)
        M=dict(np=len(P),A=A,B=B,Af=Af,Bf=Bf,skA={d['c']:i%4 for i,d in enumerate(P)},skB={d['c']:i%4 for i,d in enumerate(R)},kach=dict(podsadki_P5=float((Pa[(vl>=0)[ok]]>.5).mean()),podsadki_P9=float((Pa[(vl>=0)[ok]]>.9).mean()),prochie_P5=float((Pa[(vl<0)[ok]]>.5).sum()/len(P)),prochie_P9=float((Pa[(vl<0)[ok]]>.9).sum()/len(P)),noch_P5=float((Pb[vn>=0]>.5).mean()),noch_P9=float((Pb[vn>=0]>.9).mean()),noch_prochie_P5=float((Pb[vn<0]>.5).sum()/len(R)),noch_prochie_P9=float((Pb[vn<0]>.9).sum()/len(R)))); pickle.dump(M,open(mf,'wb')); print('sudya',{k:round(v,3) for k,v in M['kach'].items()},flush=True)
    O=[];N=[]
    for d in D:
        mA=M['Af'][M['skA'][d['c']]] if d['c'] in M.get('skA',{}) else M['A']; p=mA.predict_proba(d['X'])[:,1]; j=np.flatnonzero((p>.1)&(d['V']['vl']==-1)); q=pd.DataFrame({k:d['V'][k][j] for k in KOL}); q['P']=p[j]
        for k in DOP: q[k]=d['V'][k][j] if k in d['V'] else np.nan
        q['Tfmx']=d['V']['Tf'][j].max(1) if 'Tf' in d['V'] else np.nan; q['i']=j; q['c']=d['c']; im=None
        for k_,nm in enumerate(('Tg','Tr','Ti','Tz','Ty5')): q[nm]=d['V']['Tb'][j,k_]
        q['_x']=list(d['X'][j]); O.append(q)
        if len(d['Xn']): mB=M['Bf'][M['skB'][d['c']]] if d['c'] in M.get('skB',{}) else M['B']; p=mB.predict_proba(d['Xn'])[:,1]; j=np.flatnonzero((p>.1)&(d['W']['vl']<0)); q=pd.DataFrame({k:d['W'][k][j] for k in NK}); q['P']=p[j]; q['i']=j; q['c']=d['c']; N.append(q)
    O=pd.concat(O,ignore_index=True); N=pd.concat(N,ignore_index=True); pickle.dump(dict(O=O,N=N,nk=len(D),kach=M['kach'],kus=[d['c'] for d in D]),open(vyh+'/vse.ch','wb')); os.replace(vyh+'/vse.ch',vyh+'/vse.pkl'); print('   kandidatov P>.5:',int((O.P>.5).sum()),'P>.9:',int((O.P>.9).sum()),'nochnyh P>.5:',int((N.P>.5).sum()),'P>.9:',int((N.P>.9).sum()),'vsego s',round(time.time()-t0),flush=True)
if __name__=='__main__':
    while True:
        try: prohod(sys.argv[1],sys.argv[2],int(sys.argv[3]))
        except Exception as e: import traceback; print('OSHIBKA',repr(e)[:200],traceback.format_exc()[-500:],flush=True)
        if len(sys.argv)<5: break
        time.sleep(60*float(sys.argv[4]))
