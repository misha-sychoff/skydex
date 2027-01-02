# №350: VISTA (VIKING DR4, VHS DR5), VST ATLAS, KiDS DR5, UKIDSS LAS9 у мест вспышек: конусы 2.5" по одному (зеркало VizieR в ЮАР)
# python3 viking350.py <mesta.csv: nn,ra,de> <папка> <viking,atlas,kids,las,vhs>
import sys,time,requests,pandas as pd,os
from concurrent.futures import ThreadPoolExecutor as TPE
P=pd.read_csv(sys.argv[1]); O=sys.argv[2]; os.makedirs(O,exist_ok=True); H={'User-Agent':'python-requests (citizen astronomy research)'}; S=requests.Session()
# некоторые столбцы зеркало не отдаёт по имени (ответ пустой), поэтому для VISTA и UKIDSS просим всё ('**') и оставляем нужное
NUZH={'viking':['_r','RAJ2000','DEJ2000','prim','Mclass']+[x for b in ('Z','Y','J','J2','H','Ks') for x in (b+'-MJD',b+'ap3','e_'+b+'ap3')],'vhs':['_r','RAJ2000','DEJ2000','prim','Mclass']+[x for b in ('Y','J','H','Ks') for x in (b+'MJD',b+'ap3','e_'+b+'ap3')],'atlas':['_r','RAJ2000','DEJ2000','Mclass']+[x for b in 'UGRIZ' for x in (b+'ap3','e_'+b+'ap3')],'kids':['_r','RAJ2000','DEJ2000','rmag','e_rmag','S/G']+[x for b in ('u','g','r','i1','i2') for x in (b+'magGAAP','e_'+b+'magGAAP')],'las':['_r','RAJ2000','DEJ2000','m','cl','Epoch','Ymag','e_Ymag','Jmag1','e_Jmag1','Jmag2','e_Jmag2','Hmag','e_Hmag','Kmag','e_Kmag']}
SRC={'viking':'II/382/viking4','vhs':'II/367/vhs_dr5','atlas':'II/350/vstatlas','kids':'II/383/kids_dr5','las':'II/319/las9'}
def q(a):
    nn,ra,de,s=a; p=[('-source',SRC[s]),('-c',f'{ra:.6f} {de:+.6f}'),('-c.rs','2.5'),('-out.max','10')]+[('-out',c) for c in (['**'] if s in ('viking','vhs','las') else NUZH[s])]
    for k in range(6):
        try:
            r=S.get('https://vizier.idia.ac.za/viz-bin/asu-tsv',params=p,headers=H,timeout=90)
            if r.status_code==200 and '#' in r.text:
                L=[x for x in r.text.split('\n') if x and not x.startswith('#')]
                if len(L)<4: return []
                h=L[0].split('\t'); return [dict({a_:b_ for a_,b_ in zip(h,[v.strip() for v in x.split('\t')]) if a_ in NUZH[s]},nn=nn) for x in L[3:] if x.strip()]
        except Exception as e: pass
        time.sleep(3+4*k)
    return None
for s in sys.argv[3].split(','):
    f=f'{O}/{s}.csv'
    if os.path.exists(f): print(s,'est',flush=True); continue
    Z=[(int(r.nn),r.ra,r.de,s) for r in P.itertuples() if s!='viking' or (150<r.ra<234 or 125<r.ra<143 or r.ra<60 or r.ra>325)]; R=[]; net=0; t0=time.time()
    with TPE(4) as ex:
        for i,x in enumerate(ex.map(q,Z)):
            if x is None: net+=1
            else: R+=x
            if i%200==0: print(time.strftime('%H:%M:%S'),s,i,len(Z),len(R),net,flush=True)
    pd.DataFrame(R).to_csv(f,index=False); print(time.strftime('%H:%M:%S'),s,'gotovo',len(R),'mest',len({x['nn'] for x in R}),'sboi',net,f'{time.time()-t0:.0f} s',flush=True)
print('KONEC',flush=True)
