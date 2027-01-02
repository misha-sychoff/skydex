
# N343 smotri343.py : lupa i kartinka dlya proizvol'nogo kandidata karty (kusok, nomer stroki). python3 smotri343.py spisok.json vyhod.pkl : [[c,i],...]
import sys,os,json,pickle,numpy as np; sys.path.insert(0,'/content/nb3'); import konv343 as KV, lupa_n as L, nevozm343 as NV
def delo(a):
    c,i=a
    try:
        z=np.load(f'/content/nb3/karta/{c}.npz'); m=json.loads(str(z['meta'])); L.PUT[c]=dict(g=m['g'],y=m['y'],crval=m['crval'],crpix=m['crpix'],kad=[dict(mjd=k[0],f=k[1],see=k[3],im=q,k=kk) for k,q,kk in zip(m['kad'],m['im'],m['kk'])]); V={k[2:]:z[k] for k in z.files if k.startswith('v_')}; r=dict(c=c,id=f'{c}_m{i}',vid='s'); 
        for k in ('y','x','dy','dx','t0','t1','zn','ra','de','S','F'): r[k]=float(V[k][i])
        _,d=KV.lup(r)
        if d is None: return None
        d.update(r); K=m['kad']; f=z['LF'][i].astype(np.float32); w=z['LE'][i].astype(np.float32); d['kr']=(np.array([k[0] for k in K]),np.array(['grizy'.index(k[1]) for k in K]),np.array([k[2] for k in K]),f,w); d['Tb']=V['Tb'][i]; return d
    except Exception as e: return dict(id=f'{c}_m{i}',osh=repr(e)[:200])
if __name__=='__main__':
    from multiprocessing import get_context
    A=json.load(open(sys.argv[1]))
    with get_context('fork').Pool(8) as p: R=[x for x in p.imap(delo,A) if x]
    pickle.dump(R,open(sys.argv[2],'wb')); print('KONEC',len(A),len(R),[x['osh'] for x in R if 'osh' in x][:3])
