# N343 blik343.py : opticheskie bliki: yarkaya zvezda naprotiv centra polya. python3 blik343.py vhod.json vyhod.pkl : [[c,ra,de,mjd,mag,metka],...]
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,pickle,numpy as np; sys.path.insert(0,'/content/nb3'); import kamera343 as KA,kat343 as KT
from concurrent.futures import ThreadPoolExecutor
G=KT.Kat('gaia','/content/nb3/kesh',8); K=KA.Kamera(G,'/content/nb3/kesh')
def obr(x,y,z):
    x=x+z['sd'][0]; y=y+z['sd'][1]; a=np.radians(z['pa']); ra,de=KA.pix2sky(np.array([-(x*np.cos(a)+y*np.sin(a))/.25]),np.array([(-x*np.sin(a)+y*np.cos(a))/.25]),(z['ra'],z['de']),(0.,0.)); return float(ra[0]),float(de[0])
def delo(a):
    c,ra,de,mjd,mag,met=a
    try:
        m=json.loads(str(np.load(f'/content/nb3/karta/{c}.npz')['meta'])); i=int(np.argmin([abs(k[0]-mjd) for k in m['kad']])); z=K.snimok(c,m['im'][i])
        if z is None: return None
        x,y=K.kam(np.array([ra]),np.array([de]),z); x,y=float(x[0]),float(y[0]); O=[]
        for zn in (-1,1):
            r0,d0=obr(zn*x,zn*y,z)
            for k in G.razdely([r0],[d0],900.)[0]:
                S,T=K.yark(k)
                if T is None: continue
                j=T.query_ball_point(KA.xyz(r0,d0),900./206265); j=[q for q in j if S[q,2]<11.5]
                if j: px,py=K.kam(S[j,0],S[j,1],z); O+=[(zn,float(p-zn*x),float(q-zn*y),float(g)) for p,q,g in zip(px,py,S[j,2])]
        return dict(c=c,ra=ra,de=de,mjd=m['kad'][i][0],f=m['kad'][i][1],mag=mag,met=met,x=x,y=y,pa=z['pa'],zv=O)
    except Exception as e: return dict(c=c,osh=repr(e)[:150])
if __name__=='__main__':
    A=json.load(open(sys.argv[1]))
    with ThreadPoolExecutor(6) as p: R=[r for r in p.map(delo,A) if r]
    pickle.dump(R,open(sys.argv[2],'wb')); print('KONEC',len(A),len(R),[r['osh'] for r in R if 'osh' in r][:3])
