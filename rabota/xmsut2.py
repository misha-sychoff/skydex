# N335 xmsut.py <papka> <PImin> <PImax> <chast' imeni ob,...> : XMM pn Timing -> baricentricheskie vremena (s ot MJD 50814 TDB), /content/orb/xmf/<ob>.npz t,pi
import sys,os,re,numpy as np,pandas as pd; sys.path.insert(0,'/content/orb'); import chten as H,xmmt,xorb
out=sys.argv[1]; p0,p1=int(sys.argv[2]),int(sys.argv[3]); os.makedirs(out,exist_ok=True); X=pd.concat([pd.read_parquet(f) for f in ('/content/orb/xm321.parquet','/content/orb/xmm321.parquet') if os.path.exists(f)]).drop_duplicates('ob')
for s in sys.argv[4].split(','):
    for _,r in X[X.ob.str.contains(s)].iterrows():
        f=f'{out}/{r.ob}.npz'
        if os.path.exists(f): print('est',r.ob); continue
        k=r['keys']; k=k if not isinstance(k,str) else eval(k); b=H.vzyat(k[0]); t,pi,G,md=xmmt.fajl(b); del b; i=np.argsort(t,kind='stable'); t,pi=t[i],pi[i]; q=(pi>=p0)&(pi<=p1); t,pi=t[q],pi[q]; g=H.bez_vspleskov(t,G); t,pi=t[g],pi[g]; n=H.nic.napr(r.ra,r.dec); w=np.arange(t[0]-20,t[-1]+21,10.); c=xorb.baric(re.search(r'P(\d{10})',r.ob).group(1))(w)@n/H.C; np.savez(f,t=t+np.interp(t,w,c),pi=pi.astype(np.int32)); print(r.im,r.ob,md,len(t),round(t[-1]-t[0]),'MJD',round(50814+t[0]/86400,4),flush=True)
print('KONEC')
