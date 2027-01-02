# N357 kam357.py : gde na kamere stoyali "ischeznuvshie" mesta v yarkie sezony i kakie yarkie zvyozdy ryadom (sdvigi v pikselyah kassety i na nebe)
import sys,os,pickle,json,numpy as np; sys.path.insert(0,'/content/nb3'); import kamera343 as KA, kat343 as KT
from concurrent.futures import ThreadPoolExecutor as TPE
I=pickle.load(open('/content/nb3/'+(sys.argv[1] if len(sys.argv)>1 else 'ischez_c.pkl')+'','rb')); H,Z=I['H'],I['Z']; os.makedirs('/content/nb3/kesh',exist_ok=True); G=KT.Kat('gaia','/content/nb3/kesh',8); K=KA.Kamera(G,'/content/nb3/kesh')
def odin(i):
    d=H[i]; z0=Z[i]
    if d is None or 'er' in d: return i,None
    k=sorted([x for x in d['kad'] if x[2]>2*x[3]],key=lambda x:-x[2]/max(x[3],.01)); vz=[]; no=set()
    for x in k:
        if int(x[0]) in no: continue
        no.add(int(x[0])); vz.append(x)
        if len(vz)>=4: break
    o=[]
    for x in vz:
        try:
            z=K.snimok(z0['c'],x[5])
            if z is None: continue
            ch,u,v=K.chip(z,d['ra1'],d['de1'])
            if ch is None: continue
            q=K.zvezdy(z,ch,u,v,3400.); q=q[q[:,2]<11.5] if len(q) else q; mg=23.9-2.5*np.log10(max(x[2],.1)); pz=K.prizrak(z0['c'],x[5],d['ra1'],d['de1'],mg)
            o.append(dict(t=x[0],f=x[1],F=x[2],ch=ch,u=round(u,1),v=round(v,1),pa=round(z['pa'],3),ra=z['ra'],de=z['de'],zv=np.round(q,1).tolist(),prz=pz.get('prz'),prG=pz.get('prG'),prR=pz.get('prR')))
        except Exception as e: o.append(dict(er=repr(e)[:100]))
    return i,o
O={}; 
with TPE(24) as ex:
    for n,(i,o) in enumerate(ex.map(odin,list(H)),1):
        O[i]=o
        if n%200==0 or n==len(H): print(n,len(H),flush=True); pickle.dump(O,open('/content/nb3/'+(sys.argv[2] if len(sys.argv)>2 else 'kam357_c.pkl')+'','wb'))
print('KONEC',flush=True)
