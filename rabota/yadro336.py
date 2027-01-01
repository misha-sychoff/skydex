# N336 yadro336.py : treugol'niki so soglasovannymi sdvigami i yadro (k-truss) v grafe slabyh shodstv
import numpy as np; from numba import njit,prange
@njit(parallel=True)
def zamk(st,en,sos,lag,ri,rj,rl,zhiv,T,tol):
    """dlya kazhdogo rebra (i->j, sdvig l): chislo c, dlya kotoryh est' rebra i->c i j->c s l_ij + l_jc = l_ic (mod T). Sosedi otsortirovany po (sosed, sdvig); graf v obe storony"""
    m=len(ri); K=np.zeros(m,np.int32)
    for e in prange(m):
        if not zhiv[e]: continue
        i=ri[e]; j=rj[e]; a=st[i]; b=st[j]; k=0
        while a<en[i] and b<en[j]:
            if sos[a]<sos[b]: a+=1
            elif sos[a]>sos[b]: b+=1
            else:
                c=sos[a]; a2=a
                while a2<en[i] and sos[a2]==c: a2+=1
                b2=b
                while b2<en[j] and sos[b2]==c: b2+=1
                f=False
                for p in range(a,a2):
                    for q in range(b,b2):
                        d=(rl[e]+lag[q]-lag[p])%T; d=min(d,T-d)
                        if d<=tol: f=True
                k+=f; a=a2; b=b2
        K[e]=k
    return K
def graf(i,j,l,n,T):
    """dvustoronnij graf: i->j sdvig l, j->i sdvig -l"""
    s=np.r_[i,j]; d=np.r_[j,i]; L=np.r_[l,(-l)%T]; o=np.lexsort((L,d,s)); s=s[o]; return np.searchsorted(s,np.arange(n)),np.searchsorted(s,np.arange(n),'right'),d[o].astype(np.int32),L[o].astype(np.int32)
def yadro(i,j,l,n,T,k=2,tol=2,log=print):
    """ubiraet rebra, kotorye zamknuty men'she k raz, poka est' chto ubirat'"""
    idx=np.arange(len(i)); first=None
    for sh in range(50):
        g=graf(i,j,l,n,T); K=zamk(*g,i.astype(np.int32),j.astype(np.int32),l.astype(np.int32),np.ones(len(i),np.bool_),T,tol)
        if first is None: first=np.bincount(K)[:12]; log('reber',len(i),'zamknutyh treugol\'nikov na rebro',first.tolist(),flush=True)
        q=K>=k
        if q.all() or not len(i): break
        i,j,l,idx=i[q],j[q],l[q],idx[q]
        if not len(i): break
    log('yadro k=',k,'reber',len(i),'uzlov',len(np.unique(np.r_[i,j])),flush=True); return idx,first
