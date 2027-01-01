# N343 perebin.py : tot zhe kub s eshche bolee krupnymi pikselyami (2" ili 4"): python3 perebin.py <vhod.npz> <vyhod.npz> <g2>
import sys,json,numpy as np; sys.path.insert(0,'/content/ps'); import ps1kub as K,rice as RI
from scipy.ndimage import zoom
def delat(a,b,g):
    Q,V,E,C,R,m=K.chit(a,'QVECR'); N,H,W=Q.shape; h,w=H//g*g,W//g*g; L=[]
    for i in range(N):
        e=E[i]; yy=np.minimum(np.arange(H)/16.,e.shape[0]-1); xx=np.minimum(np.arange(W)/16.,e.shape[1]-1); y0=yy.astype(int); x0=xx.astype(int); y1=np.minimum(y0+1,e.shape[0]-1); x1=np.minimum(x0+1,e.shape[1]-1); fy=(yy-y0)[:,None]; fx=(xx-x0)[None]; s=(e[y0][:,x0]*(1-fx)+e[y0][:,x1]*fx)*(1-fy)+(e[y1][:,x0]*(1-fx)+e[y1][:,x1]*fx)*fy
        ok=Q[i]!=-32768; x=np.where(ok,K.razv(np.where(ok,Q[i],0))*s,0.); c=lambda z:z[:h,:w].reshape(h//g,g,w//g,g).sum((1,3)); n=c(ok.astype(np.float32)); X=np.where(n>=.6*g*g,c(x)/np.maximum(n,1)*g*g,np.nan).astype(np.float32); mm,ss=RI.fon(X,48 if g==2 else 32)
        if mm is None: continue
        X-=mm; z=X/ss; bad=~np.isfinite(z); z[bad]=0; q=K.szhat(z); q[bad]=-32768; v=np.round(c((V[i]&15).astype(np.float32))/g/g).astype(np.uint8); f=np.round(c((V[i]>>4).astype(np.float32))/g/g).astype(np.uint8); k=dict(m['kad'][i]); k['see']=float(np.hypot(k['see'],0.)/g); k['sh']=float(np.median(ss)); k['sha']=q.shape; zc=np.zeros(q.shape,np.uint8); L.append(((K.pak(q),K.pak((v|(f<<4)).astype(np.uint8)),K.pak(zc),K.pak(zc),ss.astype(np.float16)[::16,::16]),k))
    y=dict(m['y']); y['g2']=g; K.zapis(b,y,m['g']*g,L,[])
if __name__=='__main__': delat(sys.argv[1],sys.argv[2],int(sys.argv[3])); print('gotovo',sys.argv[2])
