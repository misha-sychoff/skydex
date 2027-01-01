# N336 pary336.py : vse pary zvyozd Kepler, vse sdvigi, bez propuskov; odin i tot zhe ryad sobytij u dvuh raznyh zvyozd. + povtor ryada vnutri odnoj zvezdy
import numpy as np,json,sys,os,time; from numba import njit,prange,set_num_threads,get_num_threads,get_thread_id
O='/content/kep/'
LF=np.concatenate([[0.],np.cumsum(np.log10(np.arange(1,3000)))])
@njit(cache=True)
def luchshij(D,k,LF):
    """otsortirovannye raznosti -> (lg p, chislo sovpavshih, sdvig, ozhidanie)"""
    e=0; lo=0; hi=0; best=0.; bk=0; bl=0; bm=0.
    for q in range(k):
        if e<q: e=q
        while e<k and D[e]<=D[q]+2: e+=1
        c=e-q
        if c<3: continue
        while lo<k and D[lo]<D[q]-500: lo+=1
        while hi<k and D[hi]<=D[q]+502: hi+=1
        lam=max((hi-lo-c)*3./1000.,k*3./60000.,1e-4)
        if c<=lam: continue
        v=c*np.log10(lam)-lam/np.log(10.)-LF[c]
        if v<best: best=v; bk=c; bl=D[q]+1; bm=lam
    return best,bk,bl,bm
@njit(cache=True)
def unik(t1,s1,t2,s2,L):
    """skol'ko raznyh sobytij pervoj zvezdy nashli paru pri sdvige L (bez povtornogo schyota)"""
    k=0; j=0
    for a in range(len(t1)):
        z=t1[a]+L
        while j<len(t2) and t2[j]<z-1: j+=1
        b=j
        while b<len(t2) and t2[b]<=z+1:
            if s2[b]==s1[a]: k+=1; break
            b+=1
    return k
@njit(cache=True)
def kmin_(lam,por,LF):
    """naimen'shee chislo sovpadenij, pri kotorom lg p < por"""
    k=4
    while k<2900 and not (k>lam and k*np.log10(lam)-lam/np.log(10.)-LF[k]<por): k+=1
    return k
@njit(parallel=True,cache=True)
def pary(t,s,st,en,rezh,por,nmax,LF,nul):
    """rezh 0 pryamo, 1 vtoraya zvezda perevernuta vo vremeni, 2 vtoraya zvezda s obratnym znakom. nul: shirina zony okolo nulevogo sdviga (kontrol' pribora), ona ne uchityvaetsya.
    schyot: raznosti v yashchikah po 3 kadra (dva sosednih yashchika pokryvayut lyuboe okno v 3 kadra), polnyj razbor tol'ko esli v pare yashchikov nabralos' kmin"""
    n=len(st); NT=get_num_threads(); R=np.zeros((NT,nmax,6),np.float64); C=np.zeros(NT,np.int64); S=np.zeros(NT,np.int64); G=np.zeros(NT,np.int64); OF=3*50000; KM=np.zeros(4001,np.int64)
    for q in range(4001): KM[q]=kmin_(max((q*40.)*3./140000.,1e-4),por,LF)
    for ii in prange(n):
        i=(ii*7919)%n; h=get_thread_id(); x=t[st[i]:en[i]]; xs=s[st[i]:en[i]]; D=np.empty(len(x)*400,np.int32); cnt=np.zeros(100003,np.uint8); nr=0
        for j in range(i+1,n):
            m=en[j]-st[j]; km=min(KM[min(4000,int(len(x)*m/40.))],250); fl=False; k=0
            if rezh==1:
                e=en[j]-1
                for a in range(len(x)):
                    for b in range(m):
                        if xs[a]==s[e-b]: d=-t[e-b]-x[a]; d=d%OF; D[k]=d; k+=1
            else:
                zn=-1 if rezh==2 else 1; e=st[j]
                for a in range(len(x)):
                    for b in range(m):
                        if xs[a]==zn*s[e+b]:
                            d=t[e+b]-x[a]
                            if abs(d)>nul: D[k]=d+OF//2; k+=1
            for a in range(k):
                q=D[a]//3+1; cnt[q]+=1
                if cnt[q]+max(cnt[q-1],cnt[q+1])>=km: fl=True
            for a in range(k): cnt[D[a]//3+1]=0
            nr+=k
            if not fl: continue
            G[h]+=1; Q=np.sort(D[:k]); v,c,l,lam=luchshij(Q,k,LF)
            if v<por:
                if rezh==1: R_=c
                else:
                    l-=OF//2; y=t[st[j]:en[j]]; R_=unik(x,xs,y,(s[st[j]:en[j]]*zn).astype(np.int8),l)
                if R_<4: continue
                v=R_*np.log10(lam)-lam/np.log(10.)-LF[R_]
                if v<por and C[h]<nmax: q=C[h]; R[h,q,0]=i; R[h,q,1]=j; R[h,q,2]=l; R[h,q,3]=R_; R[h,q,4]=lam; R[h,q,5]=v; C[h]+=1
        S[h]+=nr
    return R,C,S,G
@njit(parallel=True,cache=True)
def sam(t,s,st,en,LF,lmin=5):
    """povtor vnutri odnoj zvezdy na lyubom sdvige: lg p, sovpavshih, sdvig, ozhidanie, chislo raznyh faz po modulyu sdviga"""
    n=len(st); R=np.zeros((n,6))
    for i in prange(n):
        x=t[st[i]:en[i]]; xs=s[st[i]:en[i]]; m=len(x)
        if m<4 or m>400: continue
        D=np.empty(m*(m-1)//2,np.int32); k=0
        for a in range(m):
            for b in range(a+1,m):
                if xs[a]==xs[b] and x[b]-x[a]>=lmin: D[k]=x[b]-x[a]; k+=1
        if k<3: continue
        Q=np.sort(D[:k]); v,c,l,lam=luchshij(Q,k,LF)
        if v>=0: continue
        u=unik(x,xs,x,xs,l); R[i,0]=u*np.log10(lam)-lam/np.log(10.)-LF[u]; R[i,1]=u; R[i,2]=l; R[i,3]=lam
        ph=np.empty(u,np.float64); q=0
        for a in range(m):
            for b in range(a+1,m):
                if xs[a]==xs[b] and abs(x[b]-x[a]-l)<=1:
                    if q<u: ph[q]=x[a]%l; q+=1
                    break
        ph=np.sort(ph[:q]); nf=0
        for a in range(q):
            if a==0 or ph[a]-ph[a-1]>max(3.,.01*l): nf+=1
        if nf>1 and ph[0]+l-ph[q-1]<=max(3.,.01*l): nf-=1
        R[i,4]=nf
    return R
def sob(gg,mn,mx,log=print):
    K=[];T=[];V=[];Wd=[];C=[];MN=[]
    for g in gg:
        d=np.load(f'{O}ev_{g}.npz'); q=~d['bad']; K.append(d['kic'][q]); T.append(d['t'][q]); V.append(d['v'][q]); Wd.append(d['w'][q]); C.append(d['ch'][q]); MN.append(d['mnogo'])
    K,T,V,Wd,C=map(np.concatenate,(K,T,V,Wd,C)); o=np.lexsort((T,K)); K,T,V,Wd,C=K[o],T[o].astype(np.int32),V[o],Wd[o],C[o]; s=np.where(V>0,1,-1).astype(np.int8); u,st=np.unique(K,return_index=True); en=np.append(st[1:],len(K)); m=en-st; log('zvyozd s sobytiyami',len(u),'sobytij',len(K),'| >=mn',int((m>=mn).sum()),'> mx',int((m>mx).sum()),flush=True); ok=(m>=mn)&(m<=mx); return dict(kic=u[ok],st=st[ok],en=en[ok],t=T,s=s,v=V,w=Wd,ch=C,mnogo=np.unique(np.concatenate(MN)),K=K)
def filtr(E,por=-6.,log=print):
    """ubrat' zvyozdy, kotorye povtoryayut sami sebya (zatmennye, aktivnye s periodom): ih ryady sovpadayut drug s drugom trivial'no"""
    R=sam(E['t'],E['s'],E['st'],E['en'],LF); m=E['en']-E['st']; per=(R[:,0]<por)|((R[:,0]<-4)&(R[:,1]>.25*m)); log('povtoryayut sami sebya',int(per.sum()),'iz',len(m),'ostalos',int((~per).sum()),'sobytij',int(m[~per].sum()),flush=True); return R,per
if __name__=='__main__':
    set_num_threads(int(os.environ.get('NTH','8'))); gg=sorted(json.load(open(O+'gr.json'))) if sys.argv[1]=='vse' else sys.argv[1].split(','); mn,mx=int(sys.argv[2]),int(sys.argv[3]); por=float(sys.argv[4]); E=sob(gg,mn,mx); R,per=filtr(E); np.savez(f'{O}sam_{sys.argv[5]}.npz',R=R,per=per,kic=E['kic'],n=E['en']-E['st']); q=~per; st,en,kic=E['st'][q].astype(np.int64),E['en'][q].astype(np.int64),E['kic'][q]
    for rezh,im in ((0,'pryamo'),(1,'obratnoe vremya'),(2,'obratnyj znak')):
        t0=time.time(); A,C,S,G=pary(E['t'],E['s'],st,en,rezh,por,200000,LF,2); B=np.concatenate([A[h,:C[h]] for h in range(len(C))]); B=B[np.argsort(B[:,5])]; np.savez(f'{O}pary_{sys.argv[5]}_{rezh}.npz',B=B,kic=kic); print(im,'raznostej mlrd',round(S.sum()/1e9,2),'razobrano par',int(G.sum()),'nizhe poroga',len(B),'| gistogramma -lg p',np.histogram(-B[:,5],[-por,10,11,12,13,14,16,18,20,25,30,1000])[0].tolist() if len(B) else [],'| luchshie',[(int(kic[int(b[0])]),int(kic[int(b[1])]),int(b[2]),int(b[3]),round(b[4],4),round(b[5],1)) for b in B[:6]],round(time.time()-t0),'s',flush=True)
