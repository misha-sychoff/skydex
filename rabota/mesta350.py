# №350: места для проверки чужими телескопами из итоговой таблицы №343. python3 mesta350.py <itog.pkl> <mesta.csv>
import sys,pickle,os; sys.path.insert(0,os.path.dirname(os.path.abspath(sys.argv[1]))); G=pickle.load(open(sys.argv[1],'rb')); A=G['A']
k=A.vid.isin(['s','z'])&A.kach.isin(['A','B','V'])&~A.kl.str.contains('kvazar|zvezda'); A=A[k].sort_values('id').reset_index(drop=True)
D=A[['id','ra1','de1','t0','t1','F','kach','kl','izv','nom','Sl','nnoch']].rename(columns={'ra1':'ra','de1':'de','F':'F0'}); D.insert(0,'nn',range(len(D))); D.to_csv(sys.argv[2],index=False); print(len(D),D.kach.value_counts().to_dict(),D.kl.value_counts().to_dict())
