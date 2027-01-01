# N336 ekz336.py <chislo par> <sfx> : ekzamen. Ryad sobytij zvezdy A (kak est', v ee sigmah) so sdvigom L i mnozhitelem s dobavlyaetsya v krivuyu sluchajnoj zvezdy B; sobytiya ishchutsya zanovo; nahodit li sravnenie par etu kopiyu
import numpy as np,json,sys,time; import sob336 as S, pary336 as P, svoj336 as V
O='/content/kep/'
if __name__=='__main__':
    N=int(sys.argv[1]); sfx=sys.argv[2]; gg=sorted(json.load(open(O+'gr.json'))); rng=np.random.default_rng(11); E=P.sob(gg,8,300); q=np.load(f'{O}sam_{sfx}.npz'); per=set(q['kic'][q['per']].tolist()); ii=np.array([i for i,k in enumerate(E['kic']) if int(k) not in per]); V.zagr(gg); MK={g:np.load(f'{O}{g}_m.npy') for g in gg}; C0=V.C0; NT=V.NT; VS=set(E['kic'].tolist()); Bi=[k for k in range(len(V.KIC)) if len(V.IX[k])>=14]; A_=rng.choice(ii,N); B_=rng.choice(Bi,N); L_=rng.integers(600,20000,N)*rng.choice([-1,1],N); R=[]
    for s_ in (1.,.6,.4,.3):
        ok=0; tab=[]
        for a,b,L in zip(A_,B_,L_):
            ta=E['t'][E['st'][a]:E['en'][a]]-C0; x=np.zeros(NT,np.float32); ka=int(np.searchsorted(V.KIC,E['kic'][a])); m=np.zeros(NT,bool)
            for t in ta: m[max(0,t-3):t+12]=True
            for g,i in V.IX[ka]: o=V.GR[g]['c0']-C0; z=np.asarray(V.M[g][i]).astype(np.float32); z[z==-128]=0; x[o:o+len(z)]=z
            x=np.where(m,x,0.); y=np.zeros(NT,np.float32); 
            if L>0: y[L:]=x[:-L]
            else: y[:L]=x[-L:]
            T=[];SG=[]
            for g,i in V.IX[int(b)]:
                o=V.GR[g]['c0']-C0; z=np.asarray(V.M[g][i]); w=np.where(z==-128,-128,np.clip(np.round(z+s_*y[o:o+len(z)]),-127,127)).astype(np.int8)[None]; K,r=S.najti(w,np.ones(1,np.int64)>0,24,10,60); e=r[0,:K[0]]; T.append(e[:,0].astype(np.int64)+o+C0); SG.append(np.sign(e[:,1]))
            tb=np.concatenate(T).astype(np.int32); sb=np.concatenate(SG).astype(np.int8); oo=np.argsort(tb); tb,sb=tb[oo],sb[oo]; k0=E['st'][a]; ta0=E['t'][k0:E['en'][a]]; sa0=E['s'][k0:E['en'][a]]
            if len(tb)<4: tab.append((len(ta0),0,0.)); continue
            t2=np.concatenate([ta0,tb]).astype(np.int32); s2=np.concatenate([sa0,sb]).astype(np.int8); AA,C,_,_=P.pary(t2,s2,np.array([0,len(ta0)]),np.array([len(ta0),len(t2)]),0,-5.,50,P.LF,2); r=np.concatenate([AA[h,:C[h]] for h in range(len(C))]); u=P.unik(ta0,sa0,tb,sb,int(L)); lg=float(r[:,5].min()) if len(r) else 0.; ver=len(r)>0 and abs(r[r[:,5].argmin(),2]-L)<=2; tab.append((len(ta0),u,lg if ver else 0.))
        t=np.array(tab); f=t[:,2]<-14; print('sila',s_,'par',len(t),'najdeno',round(f.mean(),3),'| po chislu sobytij 8-12:',round(f[(t[:,0]<=12)].mean(),2),'13-25:',round(f[(t[:,0]>12)&(t[:,0]<=25)].mean(),2),'>25:',round(f[t[:,0]>25].mean(),2),'| po chislu perezhivshih 4-5:',round(f[(t[:,1]>=4)&(t[:,1]<6)].mean(),2),'6-8:',round(f[(t[:,1]>=6)&(t[:,1]<9)].mean(),2),'>=9:',round(f[t[:,1]>=9].mean(),2),flush=True); R.append(t)
    np.save(f'{O}ekz_{sfx}.npy',np.array(R))
