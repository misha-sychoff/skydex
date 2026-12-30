
import numpy as np, json, sys, os, time
NF=1024; W=[1,2,4,8,16,32,64,128,256,512]
def mad_lok(v,p):
    n=len(v)//p; B=v[:n*p].reshape(n,p); m=np.median(B,1); s=1.4826*np.median(np.abs(B-m[:,None]),1); s=np.median(np.stack([np.r_[s[:1],s[:-1]],s,np.r_[s[1:],s[-1:]]]),0); return np.r_[np.repeat(s,p),np.full(len(v)-n*p,s[-1])]
def beg_med(d,k=129,b=16):
    n=len(d)//b; y=np.median(d[:n*b].reshape(n,b),1); h=k//2; Y=np.pad(y,h,mode='edge'); m=np.median(np.lib.stride_tricks.sliding_window_view(Y,k),1); return np.interp(np.arange(len(d)),np.arange(n)*b+b/2,m)
def seans(E,fch,fo,T,ts,por=7.):
    N=E.shape[1]; m=np.ones(N,bool); m[(np.arange(N)%NF>=510)&(np.arange(N)%NF<515)]=False; s0=1/np.sqrt(2*abs(fo)*1e6*ts*T); O=[]; ON=[0,2,4]; OF=[1,3,5]
    D=[E[a]-E[OF].mean(0) for a in ON]; D2=[E[a]-E[ON].mean(0) for a in OF]
    for mode,DD,B in ((1,D,OF),(-1,D2,ON)):
        base=beg_med(np.mean(DD,0)); DD=[d-base for d in DD]; R=[E[b]-E[B].mean(0) for b in B]
        for w in W:
            sh=max(1,w//2); i=np.arange(0,N-w+1,sh); q=np.r_[0,np.cumsum(m.astype(float))]; q=q[i+w]-q[i]
            def bx(x): c=np.r_[0,np.cumsum(x*m)]; return (c[i+w]-c[i])/np.maximum(q,1)
            a=np.array([bx(d) for d in DD]); c=a.mean(0); s=np.maximum(mad_lok(c,max(64,NF//sh)),s0*np.sqrt(2/3)/np.sqrt(np.maximum(q,1))); z=c/s
            ok=(z>=por)&(q>=w*.5)&(a.min(0)>=.55*c)&(a.max(0)<=1.45*c)
            if not ok.any(): continue
            r=np.array([bx(x) for x in R]); ok&=np.abs(r).max(0)<=.4*c; r0=bx(E[B].mean(0)); ok&=c>=.3*np.abs(r0)
            for k in np.where(ok)[0]: O.append((mode,round(fch+fo*(i[k]+w/2-.5),4),w,round(float(z[k]),1),round(float(c[k]),6),[round(float(x),6) for x in a[:,k]],round(float(r0[k]),5)))
    B_={}
    for o in O:
        k=(o[0],int(o[1]*2))
        if k not in B_ or o[3]>B_[k][3]: B_[k]=o
    return list(B_.values())
if __name__=='__main__':
    v=sys.argv[1]; got=set(); fn=v+'_gl.jsonl'
    if os.path.exists(fn): got={json.loads(l)['id'] for l in open(fn)}
    F=open(fn,'a')
    while True:
        J=[json.loads(l) for l in open(v+'.jsonl')]; J=[j for j in J if 'ev' in j and j['id'] not in got]
        for j in J:
            p=v+'_sp/%08d.npy'%j['id']
            if not os.path.exists(p): continue
            O=seans(np.load(p).astype(np.float64),j['fch1'],-750/262144.,j['T'],1.058); F.write(json.dumps(dict(id=j['id'],cel=j['cel'],fch1=j['fch1'],ev=O))+'\n'); F.flush(); got.add(j['id'])
        if os.path.exists(v+'_STOP'): break
        time.sleep(20)
