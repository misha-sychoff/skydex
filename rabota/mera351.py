# №351: сколько призраков по трём опубликованным правилам (Waters и др. 2020, табл. 2) среди детектирований и объектов PS1 DR2
# запуск: python3 mera351.py <папка с D.pq и svyazi.pkl>
import numpy as np,pandas as pd,pickle,sys
pap=sys.argv[1]; D=pd.read_parquet(pap+'/D.pq'); G=pickle.load(open(pap+'/svyazi.pkl','rb')); PA=G['PA']; pos=pd.Series(np.arange(len(D)),index=D.index); c={k:D[k].values for k in('ota','cx','cy','mag','filterID','infoFlag','objID')}
med={'3-3':6.27,'5-6':7.11,'7-2':7.8}
def pravilo(A,V,cA,cV):
    s=A//10; r=V//10; y=A%10==V%10; o=np.full(len(A),'net',object)
    o[y&(cA==3)&(cV==3)&(((s==2)&(r==3))|((s==3)&(r==2))|((s==5)&(r==4))|((s==4)&(r==5)))]='3-3'
    o[(A==V)&(((cA==5)&(cV==6))|((cA==6)&(cV==5)))]='5-6'
    o[y&(cA==7)&(cV==2)&(((s==2)&(r==3))|((s==5)&(r==4)))]='7-2'; return o
def par(k):
    s=PA[PA[:,0]==k]; i=pos.reindex(s[:,1]).values; j=pos.reindex(s[:,2]).values
    P=pd.DataFrame(dict(pr=pravilo(c['ota'][i],c['ota'][j],c['cx'][i],c['cx'][j]),dcy=c['cy'][j]-c['cy'][i],mA=c['mag'][i],mV=c['mag'][j],f=c['filterID'][i],F1=c['infoFlag'][j],obj=c['objID'][j],j=j)); P['dm']=P.mV-P.mA
    return P[(P.dcy==0)&P.pr.isin(list(med))]
def otb(P): return P[np.abs(P.dm-P.pr.map(med).astype(float))<1.3]
p0,p1=par(0),par(1)
for r in med:
    a=p0[p0.pr==r]; print(r,'par',len(a),'sdvig',(p1.pr==r).sum(),'dm 25 50 75',np.percentile(a.dm,[25,50,75]).round(2),'zvezda',np.percentile(a.mA,[5,50,95]).round(1))
g0,g1=otb(p0),otb(p1); print('prizrakov',g0.j.nunique(),'sdvig',g1.j.nunique(),'iz',len(D)); b30=((g0.drop_duplicates('j').F1.values.astype(np.int64)>>30)&1).mean(); al=D.sample(min(400000,len(D)),random_state=1); al=al[(al.mag>19)&(al.mag<22)]; print('flag 0x40000000 u prizrakov %.3f u obychnyh %.4f'%(b30,((al.infoFlag.values.astype(np.int64)>>30)&1).mean()))
v=D.groupby('objID').agg(n=('mag','size'),t0=('obsTime','min'),t1=('obsTime','max'),m=('mag','median')); dv=v[(v.n==2)&(v.t1-v.t0<.5)]
def sch(g):
    q=g.drop_duplicates('j').groupby('obj').size(); w=v.reindex(q.index); k=q.values>=w.n.values; return q,int((k&(w.n.values==1)).sum()),int((k&(w.n.values==2)&((w.t1-w.t0).values<.5)).sum())
q0,a1,a2=sch(g0); q1,b1,b2=sch(g1); n1=(v.n==1).sum(); print('obektov',len(v),'odno detektirovanie',n1,'prizrakov',a1,b1,'dolya %.5f'%((a1-b1)/n1),'| dva za noch',len(dv),'prizrakov',a2,b2,'dolya %.4f'%((a2-b2)/max(len(dv),1)))
for lim in (21.5,21,20.5,20):
    d=dv[dv.m<lim]; print('dva za noch yarche',lim,len(d),'prizrakov',int((q0.reindex(d.index).fillna(0)>=2).sum()),'sdvig',int((q1.reindex(d.index).fillna(0)>=2).sum()))
