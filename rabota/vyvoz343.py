# N343 vyvoz343.py : szhatyj vyvoz itogovoj tablicy (A,B,G i izvestnye) s krivymi bleska i krasnymi smeshcheniyami. python3 vyvoz343.py <bukva> -> vyvoz_<bukva>.xz
import sys,os,pickle,lzma,glob,numpy as np,pandas as pd; PP=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,PP); import klass343 as KL
b=sys.argv[1]; G=pickle.load(open(PP+'/itog.pkl','rb')); A=G['A']; S,W=KL.tablica(PP+'/konv/tab.pkl'); k=(A.vid!='n')&(A.kach.isin(['A','B','G'])|(A.izv<3)|(A.hP<.02)|(A.vid=='z')); A=A[k&A.id.isin(S['R'])].copy(); A=A.drop(columns=[c for c in A if A[c].map(lambda x:isinstance(x,(list,dict,np.ndarray))).any()])
for c in A.select_dtypes('float64'): 
    if c not in ('ra','de','ra1','de1','t0','t1','tluch','tmax','tpik','hra','hde'): A[c]=A[c].astype(np.float32)
KR={}
for i in A.id: kr=S['R'][i].get('kr'); KR[i]=None if kr is None or len(kr)>5 else (np.round(np.asarray(kr[0],float),4),np.asarray(kr[1],np.int8),np.asarray(kr[2],np.int32),np.round(np.nan_to_num(np.asarray(kr[3],np.float32)),2),np.round(np.nan_to_num(np.asarray(kr[4],np.float32)),4))
def csvs(m): L=[pd.read_csv(f) for f in sorted(glob.glob(PP+'/krasn_*_'+m+'.csv')) if open(f).read(3).strip()]; return pd.concat(L,ignore_index=True).to_dict('list') if L else {}
M={n:[(r['c'],r['S'],r['sez']) for r in v] for n,v in S['M'].items()}; MK={n:[(r['c'],r['kr']) for r in v if r.get('kr') is not None and abs(r['S'])>8] for n,v in S['M'].items()}; MK={n:v for n,v in MK.items() if v}; d=lzma.compress(pickle.dumps(dict(A=A.to_dict('list'),KR=KR,M=M,MK=MK,kus=sorted(S['kus']),sp=csvs('sp'),foto=csvs('foto')),4),preset=6); open(f'{PP}/vyvoz_{b}.xz','wb').write(d); print(len(A),len(M),len(S['kus']),len(d))
