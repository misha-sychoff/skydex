# N343 posle343.py : posleizobrazheniya: yarkaya zvezda (G<13.3) lezhala na tom zhe piksele kassety v odnom iz predydushchih snimkov (do 6 minut nazad) i ostavila svet, slabee na 6.5-12.5 zv.vel.
# Najdeno 2.01.2027 po mysli canvrno (shum kamery uchit' po chuzhomu nebu): 20 iz 750 chistyh vspyshek odnoj nochi pri 1.5 sluchajnyh.
# python3 posle343.py <tab.pkl> <eksp.pkl> <posle.json> [minut mezhdu prohodami]   (pered kazhdym prohodom dopolnyaet tablicu ekspozicij)
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,pickle,time,subprocess,numpy as np; D_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,D_); import kamera343 as KA,kat343 as KT,yach343 as YC
from concurrent.futures import ThreadPoolExecutor
def prohod(ft,fe,fo):
    subprocess.run(['python3','-u',D_+'/eksp343.py',fe],stdout=open(D_+'/eksp.log','w'),stderr=subprocess.STDOUT); os.makedirs(D_+'/kesh',exist_ok=True); S=pickle.load(open(ft,'rb')); Y=YC.Yach(fe); G=KT.Kat('gaia',D_+'/kesh',8); K=KA.Kamera(G,D_+'/kesh'); O=json.load(open(fo)) if os.path.exists(fo) else {}; t0=time.time(); ne=len(Y.T)
    R=[r for r in S['R'].values() if r.get('ok2')==1 and r.get('zn',1)>0 and not (r['id'] in O and O[r['id']][1]>.98*ne)]
    def d(r):
        kd=[k for k in r['kad'] if k[2]>0]; sv=so=0.; luch=None
        for t,f,a,e in kd:
            j=int(np.argmin(np.abs(Y.T-t))); v=(a/max(e,1e-9))**2; so+=v
            if abs(Y.T[j]-t)>2e-4 or a<3*e: continue
            ch,u,w=Y.na([r['ra1']],[r['de1']],Y.E[Y.T[j]]); ch,u,w=ch[0],float(u[0]),float(w[0])
            if not ch: continue
            for q in np.flatnonzero((Y.T<Y.T[j]-1e-5)&(Y.T>Y.T[j]-.00417)):
                try: z=K.zvezdy(Y.E[Y.T[q]],ch,u,w,14.)
                except Exception: continue
                z=z[z[:,2]<13.3] if len(z) else z
                if not len(z): continue
                i=int(np.argmin(z[:,2])); dm=23.9-2.5*np.log10(max(a,1e-3))-z[i,2]
                if 6.<dm<13. and np.hypot(z[i,0],z[i,1])<14: sv+=v; luch=(round(float((Y.T[j]-Y.T[q])*1440),2),round(float(z[i,2]),2),round(float(dm),2)); break
        return r['id'],[round(sv/so,3) if so>0 else 0.,ne,luch]
    with ThreadPoolExecutor(4) as p:
        for i,x in p.map(d,R): O[i]=x
    json.dump(O,open(fo+'.v','w')); os.replace(fo+'.v',fo); print(time.strftime('%H:%M:%S',time.gmtime()),'ekspozicij',ne,'provereno',len(R),'vsego',len(O),'posleizobrazhenij (bol\'she poloviny sily)',sum(x[0]>.5 for x in O.values()),'s',round(time.time()-t0),flush=True)
if __name__=='__main__':
    while True:
        try: prohod(*sys.argv[1:4])
        except Exception as e: import traceback; print('OSHIBKA',traceback.format_exc()[-600:],flush=True)
        if len(sys.argv)<5: break
        time.sleep(60*float(sys.argv[4]))
