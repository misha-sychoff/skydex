# N343 svod.py : svodka po gotovym yacheikam karty: polnota podsadok, kandidaty, nochnye vspyshki
import numpy as np,json,sys
def chit(f):
    z=np.load(f); m=json.loads(str(z['meta'])); return z,m,{k[2:]:z[k] for k in z.files if k.startswith('v_')},{k[2:]:z[k] for k in z.files if k.startswith('n_')}
def svod(f,tiho=False):
    z,m,V,W=chit(f); r={}; prop=[]
    for e in m['L']:
        d=e.get('dg') or []
        if not d: continue
        b=max(d,key=lambda q:q[1]); s,n=b[1],b[3]
        if s>12 and (n>=2 or e['v']=='fl'): r.setdefault(e['v']+'_'+e['kl'],[]).append(bool(e['nash'])); (None if e['nash'] else prop.append((e['v'],e['kl'],round(s),n)))
    print(f.split('/')[-1],'kadrov',m['N'],'sezonov',len(m['sez']),'osh',m.get('osh_'),{k:f"{sum(a)}/{len(a)}" for k,a in r.items()}); 
    if len(V.get('y',[])): q=(V['vl']==-1)&(V['cn']>=2)&(V['S']>9); print('   kand',len(V['y']),'S>9,cn>=2: +',int((q&(V['zn']>0)).sum()),'-',int((q&(V['zn']<0)).sum()),'pusto +',int((q&(V['zn']>0)&(V['T']<5)).sum()),'-',int((q&(V['zn']<0)&(V['T']<5)).sum()),'| nochnyh',len(W.get('y',[])),'bez podsadok',int((W['vl']<0).sum()) if W else 0,'| izvestnyh mest',len(z['M_j']),'| sek',m['sek'])
    return z,m,V,W
def noch(W,n=12):
    j=np.flatnonzero(W['vl']==-1); j=j[np.argsort(-W['S'][j])][:n]
    for i in j: print('     n',round(float(W['ra'][i]),5),round(float(W['de'][i]),5),'t',round(float(W['t'][i]),3),'S',round(float(W['S'][i]),1),'mz',round(float(W['mz'][i]),1),'cc',round(float(W['cc'][i]),2),'hi',round(float(W['hi'][i]),1),'F',round(float(W['F'][i]),1),'vne',round(float(W['fo'][i]),2),'+-',round(float(W['so'][i]),2),'T',round(float(W['T'][i]),1),'v kadre',int(W['nv'][i]),'p',W['p'][i][:4].round(1))
if __name__=='__main__':
    for f in sys.argv[1:]:
        try: z,m,V,W=svod(f); noch(W) if W else None
        except Exception as e: print(f,repr(e)[:100])
