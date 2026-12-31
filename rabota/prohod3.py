# N313 stupen' 2: prohod3.py <spisok.parquet> <papka kletok> <ves.pt> <vyhod.jsonl> <lam0,lam0,...> [shirina=20]
import os,sys,time,json,numpy as np,pandas as pd,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import stopka,stupen2,set313
from set313 import *; from stupen2 import ukaz
sp=pd.read_parquet(sys.argv[1]).set_index('image_name'); sp['t']=pd.to_datetime(sp.start_time,utc=True,format='ISO8601'); sp['dn']=(sp.t-pd.Timestamp('2023-01-01',tz='UTC')).dt.total_seconds()/86400; DIR=sys.argv[2]; dev='cuda'; net=Set().to(dev); net.load_state_dict(torch.load(sys.argv[3])); net.eval(); F_=open(sys.argv[4],'a'); W=float(sys.argv[6]) if len(sys.argv)>6 else 20.; jug=sp.center_latitude.median()<0; MASK=stopka.maski(os.path.join(os.path.dirname(os.path.abspath(__file__)),'psr120.npz'))[jug]; DL=5.
got=set()
if os.path.exists(sys.argv[4]): got={(o['c'],o['i'],o['j']) for o in map(json.loads,open(sys.argv[4]))}
for c in map(float,sys.argv[5].split(',')):
    f=((sp.sub_solar_longitude-c)%360<W+DL); im=set(sp.index[f]); t0=time.time()
    while True:
        est={x[:-3] for x in os.listdir(DIR) if x.endswith('.kl')}; ost=len(im-est)
        if ost==0 or time.time()-t0>float(os.environ.get('ZHDAT','7200')): break
        time.sleep(20)
    R=[]
    for x in sorted(im&est): R+=stupen2.zagol(os.path.join(DIR,x+'.kl'))
    if not R: continue
    IN=pd.DataFrame(R); IN=IN[IN.md>=8].join(sp[['dn','sub_solar_longitude','sub_solar_latitude','spacecraft_altitude']],on='n'); 
    # kletki, gde est' podhodyashchaya para raznyh let
    G=[]
    for k,g in IN[IN.d>.2].groupby(['i','j']):
        lo=g.sub_solar_longitude.values; la=g.sub_solar_latitude.values; dn=g.dn.values; D=np.abs((lo[:,None]-lo[None]+180)%360-180); S=np.abs(la[:,None]-la[None])
        if ((D<=DL)&(S<=.35)&(dn[None]-dn[:,None]>200)).any(): G.append(k)
    G=[k for k in G if (c,)+k not in got]; B={}
    for k in G: B.setdefault((k[0]//6,k[1]//6),[]).append(k)
    print(time.strftime('%H:%M:%S'),'kusok',c,'snimkov',len(im&est),'ne dozhdalsya',ost,'kletok',len(G),flush=True); t1=time.time(); n=0; np_=0; nk=[0,0]
    for (a,b),L in sorted(B.items()):
        K=Kub(DIR,IN,a*6,a*6+6,b*6,b*6+6)
        for k in L:
            try:
                g,I,V=K.kletka(*k)
                if I is None: continue
                M=torch.zeros(704,704,dtype=torch.bool,device=dev); M[96:608,96:608]=torch.from_numpy(MASK[k].astype(np.uint8)).to(dev)>0; O,q=odno_prohod(net,I,V,g,M,dl=DL,ds=.35,raz=200.,maxp=4,por=-.5,C=K.C); O=ubrat_povtory(O); np_+=q
                for o in O: o['imena']=[(g.n[i],g.n[j]) for i,j in o.pop('pary')][:6]; o['jn']=g.n[o.pop('jr')]; o['y']-=96; o['x']-=96; nk[o['nap']<0]+=o['t']>1
                F_.write(json.dumps(dict(c=c,i=int(k[0]),j=int(k[1]),par=q,pl=round(float(M.float().sum())*4/1e6,3),O=O))+'\n'); n+=1
            except Exception as e: print(k,repr(e)[:150],flush=True)
            if n%200==0: F_.flush(); print(time.strftime('%H:%M:%S'),c,n,'iz',len(G),'par',np_,'novyh>1',nk[0],'ischezlo>1',nk[1],'sek',round(time.time()-t1),flush=True)
    F_.flush(); print(time.strftime('%H:%M:%S'),'gotov kusok',c,n,'par',np_,'novyh>1',nk[0],'ischezlo>1',nk[1],flush=True)
print('KONEC',flush=True)
