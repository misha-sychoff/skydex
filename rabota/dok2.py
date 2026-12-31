# N313 stupen' 3: dok2.py <spisok.parquet> <papka kletok> <v.jsonl> <vyhod.jsonl> [porog t=0.] : viden li predmet hot' na odnom snimke drugoj epohi, pri lyubom solnce
import os,sys,time,json,numpy as np,pandas as pd,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import stupen2; from set313 import *; from set313 import _ncc
from stupen2 import vys
sp=pd.read_parquet(sys.argv[1]).set_index('image_name'); sp['t']=pd.to_datetime(sp.start_time,utc=True,format='ISO8601'); sp['dn']=(sp.t-pd.Timestamp('2023-01-01',tz='UTC')).dt.total_seconds()/86400; DIR=sys.argv[2]; por=float(sys.argv[5]) if len(sys.argv)>5 else 0.
klyuch=lambda o:(o['c'],o['i'],o['j'],o['y'],o['x'],o['nap']); got=set()
if os.path.exists(sys.argv[4]): got={klyuch(o) for o in map(json.loads,open(sys.argv[4]))}
C={}
for l in open(sys.argv[3]):
    try: o=json.loads(l)
    except Exception: continue
    for q in o['O']:
        q=dict(q,c=o['c'],i=o['i'],j=o['j'])
        if q['t']>por and klyuch(q) not in got: C.setdefault((o['i'],o['j']),[]).append(q)
R=[]
for x in os.listdir(DIR):
    if x.endswith('.kl'): R+=stupen2.zagol(os.path.join(DIR,x))
IN=pd.DataFrame(R); IN=IN[IN.md>=8].join(sp[['dn','sub_solar_longitude','sub_solar_latitude','spacecraft_altitude']],on='n'); B={}
for k in C: B.setdefault((k[0]//4,k[1]//4),[]).append(k)
print('kandidatov',sum(map(len,C.values())),'kletok',len(C),flush=True); F_=open(sys.argv[4],'a'); t0=time.time(); n=0; H=128
gy,gx=torch.meshgrid(torch.arange(-H,H).float(),torch.arange(-H,H).float(),indexing='ij'); rr=torch.sqrt(gy**2+gx**2).cuda()
def bp(X,a=.8,b=5.): return gau(X,a)-gau(X,b)
z_=torch.randn(4,256,256).cuda(); FB=float(bp(z_)[:,40:-40,40:-40].std())
def nr(S,w): S=S*w; S=S-(S.sum((-2,-1),keepdim=True)/w.sum((-2,-1),keepdim=True).clamp(min=1))*w; return S/torch.sqrt((S**2).sum((-2,-1),keepdim=True)+1e-9)
def sovm(X,W,r,w0,md):
    """X (m,256,256), sovmestit' k r: znakovaya i bezznakovaya korrelyaciya, beryom luchshuyu"""
    m=len(X); s=torch.stack([x[w>0].abs().median() if (w>0).sum()>500 else torch.tensor(1.,device=x.device) for x,w in zip(X,W)])[:,None,None].clamp(min=1e-5); A=(X/s).clamp(-5,5); Ab=A.abs().clamp(max=5); Ab=Ab-gau(Ab,10.); L=[]
    for Q in (A,Ab): L.append(_ncc(torch.fft.rfft2(nr(Q[r][None],(W[r]*w0)[None]).expand(m,-1,-1),s=(512,512)),torch.fft.rfft2(nr(Q,W),s=(512,512)),512,md))
    z=torch.stack([L[0][1],L[1][1]]); i=z.argmax(0); d=torch.where((i==0)[:,None],L[0][0],L[1][0]); return d,z.max(0).values
for (a,b),L in sorted(B.items()):
    K=Kub(DIR,IN,a*4,a*4+4,b*4,b*4+4)
    for key in L:
        try:
            g,I,V=K.kletka(*key)
            if I is None: continue
            KL=K.C; RR=torch.cat([vys(I[u:u+32],V[u:u+32])[0] for u in range(0,len(I),32)]); sg=torch.cat([vys(I[u:u+32],V[u:u+32])[1] for u in range(0,len(I),32)])
            for q in C[key]:
                r0=np.flatnonzero(g.n.values==q['jn'])
                if not len(r0): continue
                r0=int(r0[0]); y0,x0=q['y']+96,q['x']+96; ya,xa=min(max(y0-H,0),704-2*H),min(max(x0-H,0),704-2*H); sl=(slice(None),slice(ya,ya+2*H),slice(xa,xa+2*H)); cy,cx=y0-ya,x0-xa; W=V[sl].float(); X=bp(RR[sl]*W)*W; m=len(X); r2=torch.roll(rr,(cy-H,cx-H),(0,1)) if (cy!=H or cx!=H) else rr; r2=torch.sqrt((torch.arange(2*H,device='cuda')[:,None]-cy)**2+(torch.arange(2*H,device='cuda')[None]-cx)**2.); w0=(r2>12).float(); d,z=sovm(X,W,r0,w0,14); P=d[:,None,None,:].expand(m,2*H,2*H,2); X1=varp(X,P,'bilinear'); W1=(varp(W,P,'bilinear')>.98).float(); w1=((r2>10)&(r2<56)).float(); d2,z2=sovm(X1,W1,r0,w1,4); d2=torch.where((z2>6)[:,None],d2,torch.zeros_like(d2)); P=(d+d2)[:,None,None,:].expand(m,2*H,2*H,2); X1=varp(X,P,'bilinear'); W1=(varp(W,P,'bilinear')>.98).float(); kl=varp(KL[sl].float(),P,'bilinear')>.05; s1=varp(sg[sl],P,'bilinear')
                c=(r2<6); ok=((W1*c).sum((1,2))/c.sum()>.97)&(z>7); M=(X1.abs()*c).amax((1,2)); S=(s1*c).sum((1,2))/c.sum()*FB*1.25; kk=(kl&(r2<9)).any(-1).any(-1); r_=((r2>14)&(r2<50)).float()*W1; fon=torch.stack([ (X1[u].abs()[r_[u]>0]).quantile(.9) if r_[u].sum()>200 else torch.tensor(9.,device='cuda') for u in range(m)])
                M,S,ok,kk,z,fon=[v.cpu().numpy() for v in (M,S,ok,kk,z,fon)]; dn=g.dn.values; do=ok&(dn<=q['da']+5); po=ok&(dn>=q['db']-5); E,N=(po,do) if q['nap']>0 else (do,po)
                v=E&(M>5.5*S)
                if v.sum()==0: res=dict(co=0)
                else:
                    co=float(np.median(M[v])); por_=np.maximum(.4*co,5.*S); ce=E&(.4*co>5.*S); cn=N&(.4*co>5.*S); res=dict(co=round(co,3),e_mog=int(ce.sum()),e_vid=int((ce&(M>por_)).sum()),n_mog=int(cn.sum()),n_vid=int((cn&(M>.4*co)).sum()),n_maks=round(float(M[cn].max()/co),2) if cn.any() else None,n_med=round(float(np.median(M[cn])/co),2) if cn.any() else None,fon=round(float(np.median(fon[ce|cn])/co),2) if (ce|cn).any() else None,klip=int((kk&(ce|cn)).sum()))
                F_.write(json.dumps(dict({w:q[w] for w in ('c','i','j','y','x','nap','t','z','mn','n','da','db','jn')},**res,L=[[int(dn[u]),int(g.sub_solar_longitude.values[u]),round(float(M[u]),3),round(float(S[u]),4),int(ok[u]),round(float(z[u]),1)] for u in range(m)]))+'\n'); n+=1
        except Exception as ex: print(key,repr(ex)[:200],flush=True)
    F_.flush()
print('KONEC',n,round(time.time()-t0),flush=True)
