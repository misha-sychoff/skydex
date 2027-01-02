# N343 pods343.py : sud'ba podsadok do lupy, raspisanie kadrov kazhdogo kuska. python3 pods343.py <karta> <sud> <vyhod.xz>
# PL: odna stroka na podsazhennuyu vspyshku (vid, blesk, sezon, ideal'naya sila, najdena li, P sud'i iz skladki, sila s popravkoj, tih2, kakoe uslovie srezalo); PN to zhe dlya nochnyh; RS: kadry kuska (mjd, cvet, polozhenie kamery, rezkost')
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,glob,lzma,pickle,zlib,numpy as np,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import sud343 as SU,chest343 as CH
def main(pap,sud,vyh):
    M=pickle.load(open(sud+'/sudya.pkl','rb')); PL=[]; PN=[]; RS={}; KU={}
    for f in sorted(glob.glob(pap+'/*.npz')):
        if '.ch.' in f: continue
        c=os.path.basename(f)[:-4]
        try:
            z=np.load(f)
            if 'meta' not in z.files: continue
            m=json.loads(str(z['meta'])); K=m['kad']; RS[c]=(np.array([k[0] for k in K],np.float64),np.array([CH.B5.index(k[1]) for k in K],np.int8),np.array([int(k[2]) if isinstance(k[2],(int,float)) else zlib.crc32(str(k[2]).encode())%30000 for k in K],np.int32),np.array([k[3] for k in K],np.float16)); KU[c]=(m['crval'],m['crpix'],m['g'],m['sez'])
            L=m['L']; o=f"{sud}/prz/{c}.npz"
            if not L or not os.path.exists(o): continue
            d=SU.chit(o)
            if d is None: continue
            V,W=d['V'],d['W']; luch={}; lun={}
            if len(d['X']):
                p=(M['Af'][M['skA'][c]] if c in M.get('skA',{}) else M['A']).predict_proba(d['X'])[:,1]; kS=V.get('kS',np.ones(len(p))); th=V.get('tih2',np.ones(len(p)))
                for i in np.flatnonzero(V['vl']>=0): j=int(V['vl'][i]); q=dict(P=float(p[i]),S=float(V['S'][i]),kS=float(kS[i]),tih2=int(th[i]),vne2=float(V['vne2'][i]) if 'vne2' in V else np.nan,gr=float(V['gr'][i]),cn=int(V['cn'][i]),n=int(V['n'][i]),F=float(V['F'][i]),Fs=float(V['Fs'][i]) if 'Fs' in V else np.nan,a=int(V['a'][i]),hv=0,i=int(i)); luch[j]=q if j not in luch or q['P']>luch[j]['P'] else luch[j]
                ne=[j for j,q in luch.items() if q['tih2']==0 and q['S']*q['kS']>=10 and q['P']>.5]
                if ne:
                    for j,h in zip(ne,CH.hvosty(z,m,[luch[j]['i'] for j in ne],[luch[j]['a'] for j in ne])): luch[j]['hv']=int(h[0])
            if len(d['Xn']):
                p=(M['Bf'][M['skB'][c]] if c in M.get('skB',{}) else M['B']).predict_proba(d['Xn'])[:,1]
                for i in np.flatnonzero(W['vl']>=0): j=int(W['vl'][i]); q=dict(P=float(p[i]),S=float(W['S'][i]),nv=int(W['nv'][i]),F=float(W['F'][i])); lun[j]=q if j not in lun or q['P']>lun[j]['P'] else lun[j]
            for j,e in enumerate(L):
                b=dict(c=c,j=j,v=e['v'],kl=e['kl'],mag=e['mag'],am=e.get('am'),i=e['i'],y=e['y'],x=e['x'],nash=bool(e['nash']),id=max([g[1] for g in e['dg']],default=0.) if e.get('dg') else 0.,kadr3=max([g[2] for g in e['dg']],default=0) if e.get('dg') else 0,pr=str(e.get('pr'))[:60]); q=luch.get(j)
                if q:
                    b.update({k:v for k,v in q.items() if k!='i'}); b['prich']='proshla' if (q['tih2']==1 or q['hv']) and q['S']*q['kS']>=6 and q['gr']<.5 and q['P']>(.4 if q['cn']>=2 else .75) else 'tiho' if not(q['tih2']==1 or q['hv']) else 'sila' if q['S']*q['kS']<6 else 'gryaz' if q['gr']>=.5 else 'sudya'
                else: b['prich']='ne najdena'
                PL.append(b)
                if j in lun: PN.append(dict(c=c,j=j,v=e['v'],kl=e['kl'],mag=e['mag'],**lun[j]))
        except Exception as ex: print('osh',c,repr(ex)[:150],flush=True)
    PL,PN=pd.DataFrame(PL),pd.DataFrame(PN); d=lzma.compress(pickle.dumps(dict(PL=PL.to_dict('list'),PN=PN.to_dict('list'),RS=RS,KU=KU),4),preset=6); open(vyh,'wb').write(d); print('kuskov',len(RS),'podsadok',len(PL),'nochnyh',len(PN),'bajt',len(d),flush=True)
    if len(PL): print(pd.crosstab([PL.v,PL.kl],PL.prich).to_string()); q=PL[(PL.v=='fl')|(PL.v=='sn')] if PL.v.isin(['fl','sn']).any() else PL; print(pd.crosstab(pd.cut(q.id,[0,7,10,15,25,50,1e9]),q.prich).to_string())
if __name__=='__main__': main(*sys.argv[1:4])
