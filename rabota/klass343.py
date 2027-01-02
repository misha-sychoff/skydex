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
def razobrat(r):
    o={}
    if r['vid']=='n' or r.get('kr') is None or len(r['kr'])>5: kd=sorted(r['kad']); L=[(k[0],POL.index(k[1]),k[2],k[3],1,0) for k in kd]
    else: L=noch_bin(r['kr'],r['zn'],r['t0'],r['t1'])
    v=[x for x in L if x[2]>4*x[3] and x[2]>0]; N=sorted(set(int(np.floor(x[0]-.1)) for x in v)); o['nochej']=len(N); o['cvetov']=len(set(x[1] for x in v)); o['polozh']=len(set(x[5] for x in v)) if r['vid']!='n' else 1
    o['tmax'],o['fmax'],o['cmax']=(lambda x:(x[0],x[2],POL[x[1]]))(max(v,key=lambda x:x[2])) if v else (np.nan,np.nan,''); o['mmax']=float(mag(o['fmax'])) if v else np.nan; o['dl']=max(x[0] for x in v)-min(x[0] for x in v) if v else 0.
    for c in range(5): a=[x for x in v if x[1]==c]; o['m'+POL[c]]=float(mag(max(x[2] for x in a))) if a else np.nan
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
    o['kl']=k; o['kach']='A' if o['nochej']>=2 and o['polozh']>=2 else 'B' if o['nochej']>=2 or o['polozh']>=2 else 'V'; return o
def tablica(p,vse=False):
    S=pickle.load(open(p,'rb')); R=[]
    for r in S['R'].values():
        if r.get('ok2')!=1 and not vse: continue
        q={k:v for k,v in r.items() if k not in ('st','stu','kr','kad','ms','Tb')}
        try: q.update(razobrat(r)) if r.get('ok')==1 else None
        except Exception as e: q['osh']=repr(e)[:80]
        R.append(q)
    return S,pd.DataFrame(R)
def ekzamen(S,SN):
    """izvestnye vspyshki 2009-2015: skol'ko vidno i skol'ko najdeno. SN - tablica nom -> mjd"""
    naj={}
    for r in S['R'].values():
        if r.get('izv',99)<3 and abs(r.get('dt',9e9))<250: a=naj.setdefault(r['nom'],0); naj[r['nom']]=max(a,1+(r.get('ok')==1)+(r.get('ok2')==1))
    o=[]
    for nom,v in S['M'].items():
        m=SN.get(nom); 
        if m is None or not 54980<m<57100: continue
        b=(0,0,0)
        for r in v:
            for t,n,f,w,e in r['sez']:
                if abs(t-m)<140 and f*w>b[0]: b=(f*w,e,n)
        o.append(dict(nom=nom,mjd=m,S=b[0],kadr3=b[1],kadr=b[2],naj=naj.get(nom,0)))
    return pd.DataFrame(o)
def upak(S,W,kl=None):
    """szhatyj vyvoz: tablica + krivye bleska otobrannyh + sezony izvestnyh mest"""
    KR={}
    for i in W.id: r=S['R'][i]; KR[i]=(r['kr'] if r['vid']!='n' else None,r['kad'],r['ms'],r.get('st'),r.get('stu'))
    M={n:[(r['c'],r['T'],r['n'],r['S'],r['sez'],r['kr'] if abs(r['S'])>8 else None) for r in v] for n,v in S['M'].items()}; return lzma.compress(pickle.dumps(dict(W=W.to_dict('list'),KR=KR,M=M,kus=sorted(S['kus'])),4),preset=6)
