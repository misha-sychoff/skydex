# N343 perehod343.py : perejti na novyj otbor bez povtornoj lupy. python3 perehod343.py <staryj tab.pkl> <novyj sud/vse.pkl> <novyj tab.pkl>
# stroki, kotorye est' v novom otbore, sohranyayut rezul'tat lupy i poluchayut novye kolonki (P, tih, gl, kS, slep, ...); ostal'nye vybrasyvayutsya; novye dosmotrit konv343
import sys,pickle,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import konv343 as KV
st,sud,nov=sys.argv[1:4]; S=pickle.load(open(st,'rb')); A=pickle.load(open(sud,'rb')); Q=KV.otbor(A); Q=Q.drop(columns=[c for c in ('izv','nom','dt') if c in Q]); D={r['id']:r for r in Q.to_dict('records')}; n0=len(S['R']); R={}
for i,r in S['R'].items():
    q=D.get(i)
    if q is None: continue
    r=dict(r); r.update({k:v for k,v in q.items() if k not in ('ra1','de1')}); R[i]=r
ch=sum(r.get('ok2',0)==1 for r in S['R'].values()); ch2=sum(r.get('ok2',0)==1 for r in R.values()); S['R']=R; os.makedirs(os.path.dirname(os.path.abspath(nov)),exist_ok=True); pickle.dump(S,open(nov+'.v','wb')); os.replace(nov+'.v',nov); print('staryh',n0,'chistyh',ch,'| novyj otbor',len(D),'obshchih',len(R),'chistyh',ch2,'dosmotret',len(D)-len(R))
