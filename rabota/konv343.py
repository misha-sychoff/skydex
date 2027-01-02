# PRAVKA Fable 2.01.2027 (otbor): (1) 'tiho vne okna' beretsya iz kolonki tih2 (sud343+chest343): sobstvennaya ten' sobytiya v prochih sezonah bol'she ne vybrasyvaet slabye vspyshki (v ispytanii staroe pravilo teryalo 40 % podsadok, 75-80 % slabee 15 mkYan); (2) 'propala' otbiraetsya po dole ischeznuvshego sveta gl v odnih edinicah (ran'she potok po yadru sravnivalsya so znacheniem stopki v piksele, raznica v 2.6-4.5 raza); (3) sila okna s popravkoj kS ne nizhe 7; (4) kolonka slep: 1, esli stroka proshla obshchij otbor sama, a ne tol'ko po spisku izvestnyh (dlya chestnogo ekzamena).
# N343 konv343.py : konvejer na kazhdoj mashine. Kazhdye N minut: spisok sud'i -> otbor -> lupa (0.25", otdel'nye kadry) -> katalogi -> tablica s krivymi bleska
# python3 konv343.py <karta> <sud> <vyhod> <processov lupy> <minut>
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,time,glob,zlib,pickle,traceback,warnings,numpy as np,pandas as pd; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import lupa_n as L,nebo343 as NB,kat343 as KT,kamera343 as KA,astn343 as AN,chest343 as CH
from scipy.spatial import cKDTree
xyz=KT.xyz; SNT=NB.snt(); TK=cKDTree(xyz(SNT[0],SNT[1])); POL='grizy'
def metka(Q,t):
    d,i=TK.query(xyz(Q.ra,Q.de)); Q['izv']=d*206265; Q['nom']=SNT[3][i]; Q['dt']=SNT[2][i]-Q[t]; return Q
def mesta(Q,r,kl):
    """nsob - skol'ko raznyh okon na etom meste; luch - luchshij sredi nih"""
    Q=Q.sort_values('P',ascending=False).reset_index(drop=True); T=cKDTree(xyz(Q.ra,Q.de)); vz=np.zeros(len(Q),bool); k=[]; ns=[]
    for i in range(len(Q)):
        if vz[i]: continue
        g=[j for j in T.query_ball_point(xyz(Q.ra[i],Q.de[i]),r/206265) if not vz[j]]; vz[g]=True; k.append(i); ns.append(len(set(tuple(Q[c].iat[j] for c in kl) for j in g)))
    R=Q.iloc[k].copy(); R['nsob']=ns; return R
def hvost(O,PAP,VYH,sila=10.,P0=.5,predel=900.):
    """sil'nye stroki, ne proshedshie 'prochie sezony soglasny': proverit' pravilo dvuh sezonov (chest343.dva_sezona). Otvety hranyatsya v <vyhod>/hvost.json"""
    f=VYH+'/hvost.json'; J=json.load(open(f)) if os.path.exists(f) else {}; k=(O.zn>0)&(O.tih2==0)&(O.S*O.kS.fillna(1.)>=sila)&(O.P>P0)&(O.gr<.5); q=O[k]; kl=[f'{c}:{int(i)}' for c,i in zip(q.c,q.i)]; nz=[j for j,x in enumerate(kl) if x not in J]; t0=time.time(); G={}
    for j in nz: G.setdefault(q.c.iat[j],[]).append(j)
    for c,js in G.items():
        if time.time()-t0>predel: break
        try:
            z=np.load(f'{PAP}/{c}.npz'); m=json.loads(str(z['meta'])); H=CH.hvosty(z,m,[int(q.i.iat[j]) for j in js],[int(q.a.iat[j]) for j in js])
            for j,h in zip(js,H): J[kl[j]]=[h[0],round(float(h[1]),2) if h[1]==h[1] else 0.,round(float(h[3]),3) if h[3]==h[3] else 0.]
        except Exception as e: print('hvost',c,repr(e)[:120],flush=True)
    if nz: json.dump(J,open(f+'.ch','w')); os.replace(f+'.ch',f)
    O['hv']=0; O['hvd']=0.; kk=q.index[[x in J for x in kl]]; v=[J[x] for x in kl if x in J]; O.loc[kk,'hv']=[x[0] for x in v]; O.loc[kk,'hvd']=[x[2] for x in v]; print('hvosty: strok',int(k.sum()),'novyh',len(nz),'dva sezona',int((O.hv!=0).sum()),'s',round(time.time()-t0),flush=True); return O
def otbor(A,PAP=None,VYH=None):
    # slep=1: stroka proshla obshchij otbor sama, bez podskazki spiska izvestnyh
    O,N=metka(A['O'].copy(),'t0'),metka(A['N'].copy(),'t'); O['dni']=O.t1-O.t0; T5=O[['Tg','Tr','Ti','Tz','Ty5']].to_numpy(float); O['Tmx']=np.nanmax(np.where(T5>0,T5,0.),1); tih0=np.abs(O.fo)<np.maximum(3*O.so,.06*np.abs(O.F)); o=[]
    nov='tih2' in O and O.tih2.notna().any()   # novye kolonki sud343 (chest343); esli ih net - staroe pravilo
    
    if nov and PAP:
        try: O=hvost(O,PAP,VYH)
        except Exception as e: O['hv']=0; print('hvost',repr(e)[:200],flush=True)
    tih=np.where(O.tih2.notna(),(O.tih2==1)|((O.hv!=0) if 'hv' in O else False),tih0) if nov else tih0; O['tih']=tih.astype(int); sil=(O.S*O.kS.fillna(1.)>=6.) if nov else np.ones(len(O),bool)   # chestnaya sila okna ne nizhe zayavlennyh 7
    glz=np.where(O.gl.notna(),(O.gl>.5)&(O.gl<1.5),(np.abs(O.F)>.5*O.Tmx)&(np.abs(O.F)<1.5*O.Tmx)) if nov else (np.abs(O.F)>.5*O.Tmx)&(np.abs(O.F)<1.5*O.Tmx)   # propala: ischezlo ot 50 do 150 % postoyannogo sveta, v odnih edinicah
    s=mesta(O[(O.P>.3)&(O.zn>0)&sil],1.5,['a']); s=s[(s.P>np.where(s.cn>=2,.4,.75))&(s.gr<.5)&(s.nsob<=2)&(s.tih==1)]; s['vid']='s'; s['slep']=1; o.append(s)
    e=O[(O.izv<5)&(np.abs(O.dt)<200)&(O.zn>0)&(O.P>.1)]
    if len(e): e=mesta(e,3.,['a']); e['vid']='s'; e['ekz']=1; o.append(e)
    z=O[(O.zn<0)&(O.P>.85)&(O.gr<.5)&glz&tih&sil]
    if len(z): z=mesta(z,1.5,['a']); z=z[z.nsob<=2]; z['vid']='z'; z['slep']=1; o.append(z)
    n=N[(N.P>.92)&(N.nv<40)]
    if len(n): n=n.assign(noc=np.round(n.t)); n=mesta(n,1.5,['noc']); n=n[n.nsob<=2]; n['vid']='n'; n['zn']=1; n['t0']=n.t; n['t1']=n.t+.6; n['slep']=1; o.append(n)
    Q=pd.concat(o,ignore_index=True); Q['ekz']=Q.get('ekz',0); Q['ekz']=Q.ekz.fillna(0).astype(int); Q['slep']=Q.get('slep',0); Q['slep']=Q.slep.fillna(0).astype(int); Q['id']=[f'{c}_{v}{int(i)}' for c,v,i in zip(Q.c,Q.vid,Q.i)]; Q['slep']=Q.groupby('id').slep.transform('max'); Q=Q.sort_values('ekz',ascending=False).drop_duplicates('id'); return Q.drop(columns=[c for c in ('_x','ni') if c in Q])
def tochno(l,fw,y,x):
    """mesto v odnom kadre do 0.05 pikselya"""
    A,s,_=l; r=8; g=slice(L.HW-r,L.HW+r+1); a=A[g,g]; v=np.isfinite(a); w=v/s**2; a=np.where(v,a,0.); n=2*r+1
    def chi(y,x): p=L.mof(fw,y,x,n); sw,wp,wpp,wd,wpd=w.sum(),(w*p).sum(),(w*p*p).sum(),(w*a).sum(),(w*p*a).sum(); de=max(sw*wpp-wp*wp,1e-30); f=(sw*wpd-wp*wd)/de; b=(wd-f*wp)/max(sw,1e-30); return (w*(a-f*p-b)**2).sum()
    st=.8; c0=chi(y,x)
    while st>.04:
        dv=False
        for dy,dx in ((st,0),(-st,0),(0,st),(0,-st)):
            if abs(y+dy)>7 or abs(x+dx)>7: continue
            q=chi(y+dy,x+dx)
            if q<c0-1e-9: c0,y,x,dv=q,y+dy,x+dx,True; break
        if not dv: st/=2
    return y,x
def lup(r):
    try:
        m=L.PUT[r['c']]; kd=m['kad']; g=m['g']; Y=int(round(g*r['y']+(g-1)/2)); X=int(round(g*r['x']+(g-1)/2)); t=np.array([k['mjd'] for k in kd]); f=np.array([k['f'] for k in kd]); see=np.array([k['see'] for k in kd]); v=(t>=r['t0']-.01)&(t<=r['t1']+.01); pr=L.K.PR+f"{m['y']['c']}/{m['y']['s']:03d}/"; I=np.flatnonzero(v); I=I[np.argsort(see[I])][:14]; J=[]; bd=sorted(set(f[I]))
        for b in bd: j=np.flatnonzero((~v)&(f==b)); J+=j[np.argsort(see[j])][:max(3,int(11/len(bd)))].tolist()
        o={}
        for i in list(I)+J:
            q=L.kusok((pr+kd[i]['im'],Y,X,kd[i]['k']))
            if q is not None: o[int(i)]=q
        A=[int(i) for i in I if int(i) in o]; B=[int(i) for i in J if int(i) in o]
        if len(A)<2: return r['id'],None
        zn=r['zn']; SB,_=L.stopka([o[i] for i in B],see[B]/.25); SA,_=L.stopka([o[i] for i in A],see[A]/.25); R={}
        for b in bd: j=[i for i in B if f[i]==b]; R[b]=L.stopka([o[i] for i in j],see[j]/.25)[0] if len(j)>1 else SB
        D=[(zn*(o[i][0]-R[f[i]]),o[i][1],o[i][2]) for i in A]; fw=see[A]/.25; p=L.podgon(D,fw,nac=(g*r['dy'],g*r['dx'])); p0=L.podgon([(zn*o[i][0],)+o[i][1:] for i in B],see[B]/.25,shir=(1.,),mx=0.,nac=(p['dy'],p['dx'])) if len(B)>1 else None
        ms=[]
        for i,l,w,a,e in zip(A,D,fw,p['a'],p['e']):
            if a>4.5*e: yy,xx=tochno(l,w,p['dy'],p['dx']); ms.append((t[i],yy,xx,float(np.hypot(w/2.35*e/a*1.15,.16)),a/e))
        ms=np.array(ms).reshape(-1,5); sk,zs,rz,eps=0.,0.,-1.,0.
        if len(ms)>1:
            w=1/ms[:,3]**2; tt=(ms[:,0]-ms[:,0].mean())*24; s0,s1,s2=w.sum(),(w*tt).sum(),(w*tt*tt).sum(); de=s0*s2-s1*s1; eps=1/np.sqrt(s0)
            if de>1e-9*s0*s2: vy,vx=[(s0*(w*tt*q).sum()-s1*(w*q).sum())/de for q in (ms[:,1],ms[:,2])]; ev=np.sqrt(s0/de); sk=float(np.hypot(vy,vx)*.25); zs=float(np.hypot(vy,vx)/ev)
            c=[(w*q).sum()/s0 for q in (ms[:,1],ms[:,2])]; rz=float(np.sqrt((((ms[:,1]-c[0])**2+(ms[:,2]-c[1])**2)*w).sum()/max(2*len(ms)-2,1)))
        SD,_=L.stopka(D,fw); a,e=p['a'],p['e']; S=float((a/e**2).sum()/np.sqrt((1/e**2).sum())); xi=-(X+1+p['dx']-m['crpix'][0])*.25/206265; et=(Y+1+p['dy']-m['crpix'][1])*.25/206265; r0,d0=np.radians(m['crval']); q=np.cos(d0)-et*np.sin(d0); ra=float(np.degrees(r0+np.arctan2(xi,q))%360); dec=float(np.degrees(np.arctan2((np.sin(d0)+et*np.cos(d0)),np.hypot(xi,q))))
        st=np.stack([SA,SB,SD]); u=np.maximum(np.abs(st).max((1,2)),1e-6); return r['id'],dict(sh=p['sh'],d1=p['d1'],chi=p['chi'],chi0=p['chi0'],nk=len(A),nv2=len(B),Sl=S,rz=rz,nms=len(ms),sk=sk,zs=zs,eps=eps*.25,myag=float(np.mean([o[i][2] for i in A])),vneS=float((p0['a']/p0['e']**2).sum()/np.sqrt((1/p0['e']**2).sum())) if p0 else 0.,vneF=float((p0['a']/p0['e']**2).sum()/(1/p0['e']**2).sum()) if p0 else 0.,ra1=ra,de1=dec,kad=[(round(float(t[i]),4),f[i],round(float(x),2),round(float(y),2)) for i,x,y in zip(A,a,e)],ms=np.round(ms,3).tolist(),st=np.clip(st/u[:,None,None]*127,-127,127).astype(np.int8),stu=u.tolist())
    except Exception as e: return r['id'],None
def horosho(d): return bool(.79<d['sh']<1.26 and d['d1']<max(25,.03*d['Sl']**2) and d['Sl']>7 and d['rz']<3.+.02*d['Sl'])
def nochi(kad):
    k=sorted(kad); G=[[k[0]]]; o=[]
    for a in k[1:]:
        if a[0]-G[-1][-1][0]<.5: G[-1].append(a)
        else: G.append([a])
    for g in G: a=np.array([[x[0],x[2],x[3]] for x in g],float); w=1/a[:,2]**2; o.append((float((a[:,0]*w).sum()/w.sum()),float((a[:,1]*w).sum()/np.sqrt(w.sum())),len(g)))
    return o
def chist(r,P,KM_,AS_):
    """skol'ko nochej vidna; asteroid li; prizrak li kamery"""
    q=nochi(r['kad']); v=[x for x in q if x[1]>3.5]; b=max(q,key=lambda x:x[1]); r.update(nnoch=len(v),tluch=b[0],dlit=max(v)[0]-min(v)[0] if len(v)>1 else 0.); a=AS_.blizh(b[0],r['ra1'],r['de1'],5.) if AS_ else None; r.update(ast=a[0] if a else 99.,asv=a[1] if a else np.nan,asV=a[2] if a else np.nan,asid=a[3] if a else 0); m=P[r['c']]; i=int(np.argmin([abs(k['mjd']-b[0]) for k in m['kad']])); i=min((abs(k['mjd']-b[0]),j) for j,k in enumerate(m['kad']) if abs(k['mjd']-b[0])<.4)[1]
    try: r.update(KM_.prizrak(r['c'],m['kad'][i]['im'],r['ra1'],r['de1'],23.9-2.5*np.log10(max(abs(r['F']),1e-3))))
    except Exception as e: r['prz']='?'
    r['ok2']=int(r['ok']==1 and r['prz'] in ('','?') and r['ast']>2.5)
def meta_(PAP,c): m=json.loads(str(np.load(f'{PAP}/{c}.npz')['meta'])); return dict(g=m['g'],y=m['y'],crval=m['crval'],crpix=m['crpix'],kad=[dict(mjd=k[0],f=k[1],see=k[3],im=i,k=kk) for k,i,kk in zip(m['kad'],m['im'],m['kk'])])
def izvestnye(z,m):
    """krivye v mestah izvestnyh vspyshek: ostavit' te, gde v kakoj-to sezon ili noch' yavno chto-to bylo"""
    if 'M_j' not in z.files or not len(z['M_j']): return []
    F=np.nan_to_num(z['M_f'].astype(np.float32),posinf=0,neginf=0); W=np.nan_to_num(z['M_w'].astype(np.float32)); t=np.array([k[0] for k in m['kad']]); b=np.array([POL.index(k[1]) for k in m['kad']]); o=np.argsort(t); sez=np.zeros(len(t),int); k=0
    for a,c in zip(o[:-1],o[1:]): k+=t[c]-t[a]>75; sez[c]=k
    nc=np.round(t).astype(int); R=[]
    for i,j in enumerate(z['M_j']):
        f,w=F[i],W[i]; ss=[]; 
        for q in range(k+1): u=(sez==q)&(w>0); B=(w[u]**2).sum(); ss.append((float(t[sez==q].mean()),int(u.sum()),float((f[u]*w[u]**2).sum()/max(B,1e-12)),float(np.sqrt(B)),int((f[u]*w[u]>3).sum())))
        mx=max(ss,key=lambda a:a[2]*a[3]); R.append(dict(nom=int(j),T=float(z['M_T'][i]),n=int((w>0).sum()),S=float(mx[2]*mx[3]),sez=[(round(a),n,round(c,2),round(d,3),e) for a,n,c,d,e in ss],kr=(np.round(t,3).astype(np.float64),b.astype(np.int8),f.astype(np.float16),w.astype(np.float16)) if mx[2]*mx[3]>6 and mx[4]>=2 else None))
    return R
def main(PAP,SUD,VYH,NP,MIN):
    import multiprocessing as mp
    os.makedirs(VYH,exist_ok=True); fT=VYH+'/tab.pkl'; S=pickle.load(open(fT,'rb')) if os.path.exists(fT) else dict(R={},M={},kus=set()); kg,kp=KT.Kat('gaia',VYH+'/kat'),KT.Kat('ps',VYH+'/kat'); KM_=KA.Kamera(kg,VYH+'/kat'); fa='/content/ast/ast_noch.npy'; AS_=AN.Ast(fa) if os.path.exists(fa) else None; from concurrent.futures import ThreadPoolExecutor as TPE
    while True:
        t0=time.time()
        try:
            A=pickle.load(open(SUD+'/vse.pkl','rb')); Q=otbor(A,PAP,VYH); Q=Q[~Q.id.isin(S['R'])]; C=sorted(set(Q.c)|(set(A['kus'])-S['kus'])); P={}; KR={}
            for c in C:
                try:
                    z=np.load(f'{PAP}/{c}.npz'); m=json.loads(str(z['meta']))
                    if c not in S['kus']:
                        for r in izvestnye(z,m): S['M'].setdefault(r['nom'],[]).append(dict(r,c=c))
                        S['kus'].add(c)
                    q=Q[Q.c==c]
                    if not len(q): continue
                    P[c]=dict(g=m['g'],y=m['y'],crval=m['crval'],crpix=m['crpix'],kad=[dict(mjd=k[0],f=k[1],see=k[3],im=i,k=kk) for k,i,kk in zip(m['kad'],m['im'],m['kk'])]); t=np.array([k[0] for k in m['kad']]); b=np.array([POL.index(k[1]) for k in m['kad']],np.int8); gr=np.array([int(k[2]) if isinstance(k[2],(int,float)) else zlib.crc32(str(k[2]).encode())%30000 for k in m['kad']],np.int32)
                    for v,i,id_ in zip(q.vid,q.i,q.id):
                        if v!='n': KR[id_]=(t,b,gr,z['LF'][int(i)].copy(),z['LE'][int(i)].copy())
                        else: KR[id_]=(t,b,gr,z['n_p'][int(i)].copy(),z['n_e'][int(i)].copy(),z['n_fr'][int(i)].copy())
                except Exception as e: print('kusok',c,repr(e)[:120],flush=True)
            Q=Q[Q.c.isin(P)]; Z=[dict(id=r.id,c=r.c,y=float(r.y),x=float(r.x),dy=float(r.dy),dx=float(r.dx),t0=float(r.t0),t1=float(r.t1),zn=int(r.zn)) for r in Q.itertuples()]; n=ok=0; T1=time.time(); H={}
            if Z:
                with mp.get_context('fork').Pool(NP,initializer=L.nachalo,initargs=(P,)) as pool:
                    for id_,d in pool.imap_unordered(lup,Z): H[id_]=d; n+=1
            D=Q.to_dict('records'); G=[]
            for r in D:
                d=H.get(r['id']); r['ok']=-1 if d is None else int(horosho(d)); 
                if d: r.update({k:v for k,v in d.items() if k!='st'}); r['st']=d['st']; 
                if r['ok']==1: q,i=TK.query(xyz(d['ra1'],d['de1'])); r['izv']=float(q*206265); r['nom']=int(SNT[3][i]); r['dt']=float(SNT[2][i]-r['t0']); r['kr']=KR.get(r['id']); G.append(r)
                else: r.pop('st',None)
            T2=time.time()
            for r in D: S['R'][r['id']]=r
            for r in S['R'].values():
                if r['ok']==0 and 'sh' in r and horosho(r): r['ok']=1; q,i=TK.query(xyz(r['ra1'],r['de1'])); r['izv']=float(q*206265); r['nom']=int(SNT[3][i]); r['dt']=float(SNT[2][i]-r['t0'])
            G=[r for r in S['R'].values() if r['ok']==1 and ('hP' not in r or r.get('kr') is None)]
            for r in G:
                if r.get('kr') is None:
                    z=np.load(f"{PAP}/{r['c']}.npz"); m=json.loads(str(z['meta'])); t=np.array([k[0] for k in m['kad']]); b=np.array([POL.index(k[1]) for k in m['kad']],np.int8); gr=np.array([int(k[2]) if isinstance(k[2],(int,float)) else zlib.crc32(str(k[2]).encode())%30000 for k in m['kad']],np.int32); i=int(r['i']); r['kr']=(t,b,gr,z['LF'][i].copy(),z['LE'][i].copy()) if r['vid']!='n' else (t,b,gr,z['n_p'][i].copy(),z['n_e'][i].copy(),z['n_fr'][i].copy())
            if G:
                try:
                    ra,de=[g['ra1'] for g in G],[g['de1'] for g in G]; a=kg.vokrug(ra,de,30.); b=kp.vokrug(ra,de,60.)
                    for g,x,y in zip(G,a,b): sv=abs(g['vneF'])<max(.25*abs(g['F']),0.) or g['vneS']<5; g.update(KT.pod(x,y)); g.update(KT.hozyain(y,23.9-2.5*np.log10(max(abs(g['F']),1e-3)),sv))
                except Exception as e: print('katalogi',repr(e)[:200],flush=True)
            St=[r for r in S['R'].values() if r['ok']==1 and 'prz' not in r]; P2={c:meta_(PAP,c) for c in {r['c'] for r in St}}
            if St:
                St.sort(key=lambda r:r['c'])
                with TPE(6) as ex: list(ex.map(lambda r: chist(r,P2,KM_,AS_),St))
            pickle.dump(S,open(fT+'.ch','wb')); os.replace(fT+'.ch',fT); R=S['R'].values(); v=lambda k: (sum(r['vid']==k for r in R),sum(r['vid']==k and r['ok']==1 for r in R),sum(r['vid']==k and r.get('ok2',0)==1 for r in R),sum(r['vid']==k and r.get('ok2',0)==1 and r['nnoch']>1 and r.get('cn',1)>1 for r in R)); print(time.strftime('%H:%M:%S',time.gmtime()),'kuskov',len(S['kus']),'novyh',len(Z),'proshlo',len(G),'| vsego s,n,z (bylo, lupa, chistyh, 2 nochi i 2 polozheniya):',v('s'),v('n'),v('z'),'izvestnyh',sum(r['ekz'] for r in R),sum(r['ekz'] and r['ok']==1 for r in R),'| s:',round(T1-t0),round(T2-T1),round(time.time()-T2),flush=True)
        except Exception as e: print('OSHIBKA',repr(e)[:200],traceback.format_exc()[-700:],flush=True)
        if MIN<=0: break
        time.sleep(max(60*MIN-(time.time()-t0),20))
if __name__=='__main__': main(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5]))
