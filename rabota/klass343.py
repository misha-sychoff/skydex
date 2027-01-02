# PRAVKA Fable 2.01.2027: (1) 'mezhdu' schitaetsya tol'ko vnutri odnogo cveta (staryj schet ostavlen v kolonke mezhdu_c dlya spravki); (2) 'raz' tol'ko po nocham samogo sobytiya; (3) ekzamen: kolonka naj_slep - najdeno obshchim otborom bez podskazki spiska izvestnyh (nuzhna kolonka slep iz pravlenogo konv343).
# N343 klass343.py : razbor tablicy konvejera: klass kazhdoj vspyshki, kachestvo, ekzamen na izvestnyh. import klass343 as KL; W=KL.tablica('konv/tab.pkl')
import pickle,json,os,numpy as np,pandas as pd,lzma,struct
POL='grizy'
def noch_bin(kr,zn=1,t0=None,t1=None):
    """krivaya po nocham i cvetam: [mjd, cvet, potok, oshibka, kadrov, polozhenie]"""
    t,b,g,f,w=kr[:5]; f=np.nan_to_num(np.asarray(f,float))*zn; w=np.nan_to_num(np.asarray(w,float)); k=w>0
    if t0 is not None: k&=(t>=t0-.01)&(t<=t1+.01)
    o=[]
    for c in range(5):
        j=np.flatnonzero(k&(b==c)); j=j[np.argsort(t[j])]
        if not len(j): continue
        gr=np.r_[0,np.cumsum(np.diff(t[j])>.5)]
        for q in range(gr[-1]+1): i=j[gr==q]; W=(w[i]**2).sum(); o.append((float((t[i]*w[i]**2).sum()/W),c,float((f[i]*w[i]**2).sum()/W),float(1/np.sqrt(W)),len(i),int(g[i[0]])))
    return sorted(o)
def mag(F): return 23.9-2.5*np.log10(np.maximum(F,1e-3))
def kachestvo(kr,zn,L,F,t0=None,t1=None):
    """raz - otnositel'nyj razbros kadrov odnoj nochi i cveta; mezhdu - pusto v srok mezhdu dvumya yarkimi nochami (ne dalee 6 sut ot obeih); obr - yarko, a cherez <=6 sut pusto, hotya vspyshka dlilas' >=10 sut"""
    t,b,g,f,w=kr[:5]; f=np.nan_to_num(np.asarray(f,float))*zn; w=np.nan_to_num(np.asarray(w,float)); n=np.floor(t-.1); raz=0.; vo=(w>0) if t0 is None else (w>0)&(t>=t0-1.)&(t<=t1+1.)   # tol'ko nochi samogo sobytiya: yarkij musor v drugom godu ne dolzhen portit' ocenku
    for u in set(zip(n[vo],b[vo])):
        j=(n==u[0])&(b==u[1])&vo; 
        if j.sum()<2 or (f[j]*w[j]).max()<8: continue
        m=f[j].mean(); s=max(np.sqrt(max(((f[j]-m)**2).mean()-(1/w[j]**2).mean(),0)),0.); raz=max(raz,s/max(m,1e-6))
    Y=[x for x in L if x[2]>8*x[3] and x[2]>.3*F]; P=[x for x in L if x[2]+2*x[3]<.25*F and x[3]<.1*F]; mz=0; mzc=0; ob=0.
    for p in P:
        d=[y[0]-p[0] for y in Y]; do=[-x for x in d if x<=0 and x>-6]; po=[x for x in d if x>0 and x<6]; mzc+=bool(do) and bool(po)   # staryj schet (lyubye cveta) - tol'ko dlya spravki
    for p in L:   # pusto mezhdu dvumya yarkimi nochami TOGO ZHE cveta (ne dalee 30 sut), obe yarche pustoj v 4 raza: cvet ob'ekta bol'she ne vydaetsya za propusk
        if p[3]<=0: continue
        v=max(p[2],0)+2*p[3]; do=[y for y in L if y[1]==p[1] and 0<p[0]-y[0]<30 and y[2]>8*y[3] and y[2]>4*v]; po=[y for y in L if y[1]==p[1] and 0<y[0]-p[0]<30 and y[2]>8*y[3] and y[2]>4*v]; mz+=bool(do) and bool(po)
    for p in P:
        d=[y[0]-p[0] for y in Y]; do=[-x for x in d if x<=0 and x>-6]
        if do and not [x for x in d if x>0] and len(Y)>1 and max(y[0] for y in Y)-min(y[0] for y in Y)>=10: ob=max(ob,1/max(min(do),.5))
    return raz,mz,ob,mzc
def razobrat(r):
    o={}
    if r['vid']=='n' or r.get('kr') is None or len(r['kr'])>5: kd=sorted(r['kad']); L=[(k[0],POL.index(k[1]),k[2],k[3],1,0) for k in kd]
    else: L=noch_bin(r['kr'],r['zn'],r['t0'],r['t1'])
    v=[x for x in L if x[2]>4*x[3] and x[2]>0]; N=sorted(set(int(np.floor(x[0]-.1)) for x in v)); o['nochej']=len(N); o['cvetov']=len(set(x[1] for x in v)); o['polozh']=len(set(x[5] for x in v)) if r['vid']!='n' else 1
    o['tmax'],o['fmax'],o['cmax']=(lambda x:(x[0],x[2],POL[x[1]]))(max(v,key=lambda x:x[2])) if v else (np.nan,np.nan,''); o['mmax']=float(mag(o['fmax'])) if v else np.nan; o['dl']=max(x[0] for x in v)-min(x[0] for x in v) if v else 0.
    for c in range(5): a=[x for x in v if x[1]==c]; o['m'+POL[c]]=float(mag(max(x[2] for x in a))) if a else np.nan
    o['raz'],o['mezhdu'],o['obr'],o['mezhdu_c']=kachestvo(r['kr'],r['zn'],L,max(o['fmax'] if v else 0,1e-3),r['t0'],r['t1']) if (r['vid']!='n' and r.get('kr') is not None and len(r['kr'])<=5) else (0.,0,0.,0)
    F=abs(r['F']); T=max(r.get('Tmx',0) or 0,0); svet=abs(r.get('vneS',0))>5 and abs(r.get('vneF',0))>.12*F; gaia=r.get('gg',np.nan)==r.get('gg',np.nan) and r.get('gd',9)<1.; zv=gaia and (r.get('gpms',0)>5 or abs(r.get('gplx',0))>5); tp=r.get('pext',np.nan); tochka=(tp==tp and tp<.05) or gaia; hz=r.get('hP',1)<.05
    if r.get('izv',99)<3 and abs(r.get('dt',9e9))<250: k='izv'
    elif r['vid']=='z': k='propala'
    elif zv: k='zvezda'
    elif r.get('pmb'): k='zvezda?'
    elif svet and tochka and not (hz and r.get('hd',9)<.6): k='kvazar?'
    elif hz and r.get('hd',9)<.6: k='yadro'
    elif hz: k='sverhn'
    elif svet: k='nechto na istochnike'
    else: k='bez hozyaina'
    if k in ('yadro','sverhn','bez hozyaina') and r.get('nsob',1)>1: k+=' x2'
    o['kl']=k; o['kach']='A' if o['nochej']>=2 and o['polozh']>=2 else 'B' if o['nochej']>=2 or o['polozh']>=2 else 'V'; o['kach']='G' if (o['raz']>.33 or o['mezhdu']) and o['kach']!='V' and r['zn']>0 else o['kach']; return o
def tablica(p,vse=False):
    S=pickle.load(open(p,'rb')); R=[]
    for r in S['R'].values():
        if r.get('ok2')!=1 and not vse: continue
        q={k:v for k,v in r.items() if k not in ('st','stu','kr','kad','ms','Tb')}
        try: q.update(razobrat(r)) if r.get('ok')==1 else None
        except Exception as e: q['osh']=repr(e)[:80]
        R.append(q)
    W=pd.DataFrame(R)
    if len(W) and 'tluch' in W: W['pr4']=W.c.str[:4]; W['noch']=np.floor(W.tluch-.1); q=W[W.kach.isin(['A','B','G'])&~W.kl.isin(['kvazar?','zvezda','zvezda?'])&(W.vid!='n')]; n=q.groupby(['pr4','noch']).size(); W['nns']=[int(n.get((a,b),0)) for a,b in zip(W.pr4,W.noch)]
    d=os.path.dirname(os.path.abspath(__file__)); fe,fk=d+'/eksp.pkl',d+'/yach_schet.json'   # bol'nye yachejki kamery (yach343.py): sobytie, vidnoe tol'ko v nih, ne schitaetsya nadezhnym
    if len(W) and os.path.exists(fe) and os.path.exists(fk):
        try: import yach343 as YC; W['plya']=YC.dolya(S,W,fe,fk); W['kach']=np.where((W.plya>.67)&W.kach.isin(['A','B'])&(W.zn>0),'G',W.kach)
        except Exception as e: print('yach',repr(e)[:150],flush=True)
    fp=d+'/posle.json'   # posleizobrazheniya yarkih zvezd iz predydushchih snimkov (posle343.py)
    if len(W) and os.path.exists(fp):
        try: J=json.load(open(fp)); W['pos']=[J.get(i,[0.])[0] for i in W.id]; W['kach']=np.where((W.pos>.5)&W.kach.isin(['A','B','V'])&(W.zn>0),'G',W.kach)
        except Exception as e: print('posle',repr(e)[:150],flush=True)
    return S,W
def ekzamen(S,SN):
    """izvestnye vspyshki 2009-2015: skol'ko vidno i skol'ko najdeno. SN - tablica nom -> mjd"""
    naj={}; nsl={}
    for r in S['R'].values():
        if r.get('izv',99)<3 and abs(r.get('dt',9e9))<250:
            a=naj.setdefault(r['nom'],0); naj[r['nom']]=max(a,1+(r.get('ok')==1)+(r.get('ok2')==1))
            if r.get('slep',0)==1: a=nsl.setdefault(r['nom'],0); nsl[r['nom']]=max(a,1+(r.get('ok')==1)+(r.get('ok2')==1))   # najdena obshchim otborom, bez podskazki spiska
    o=[]
    for nom,v in S['M'].items():
        m=SN.get(nom); 
        if m is None or not 54980<m<57100: continue
        b=(0,0,0)
        for r in v:
            for t,n,f,w,e in r['sez']:
                if abs(t-m)<140 and f*w>b[0]: b=(f*w,e,n)
        o.append(dict(nom=nom,mjd=m,S=b[0],kadr3=b[1],kadr=b[2],naj=naj.get(nom,0),naj_slep=nsl.get(nom,0)))
    return pd.DataFrame(o)
def upak(S,W,kl=None):
    """szhatyj vyvoz: tablica + krivye bleska otobrannyh + sezony izvestnyh mest"""
    KR={}
    for i in W.id: r=S['R'][i]; KR[i]=(r['kr'] if r['vid']!='n' else None,r['kad'],r['ms'],r.get('st'),r.get('stu'))
    M={n:[(r['c'],r['T'],r['n'],r['S'],r['sez'],r['kr'] if abs(r['S'])>8 else None) for r in v] for n,v in S['M'].items()}; return lzma.compress(pickle.dumps(dict(W=W.to_dict('list'),KR=KR,M=M,kus=sorted(S['kus'])),4),preset=6)
