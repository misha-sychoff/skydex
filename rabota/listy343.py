# N343 listy343.py : listy kartinok dlya razmetki glazami (Gemini). python3 listy343.py <bukva mashiny> <papka> [n na liste] [klyuch uzhe sdelannyh .csv]
import sys,os,csv,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import klass343 as KL; from PIL import Image,ImageDraw
def list_(R,ids,f,nc=5,m=2):
    n=len(ids); nr=-(-n//nc); w=49*m; W=nc*(3*w+14)+4; H=nr*(w+18)+4; I=Image.new('L',(W,H),90); d=ImageDraw.Draw(I)
    for k,i in enumerate(ids):
        r=R[i]; st=r['st'].astype(float)*np.array(r['stu'])[:,None,None]/127; s=1.48*np.median(np.abs(st[2]-np.median(st[2])))+1e-6; y=(k//nc)*(w+18)+3; x=(k%nc)*(3*w+14)+4; d.text((x+1,y),str(k+1),fill=255)
        for j,im in enumerate(st): v=max(6*s,.35*np.abs(st[2][18:31,18:31]).max()) if j==2 else max(6*s,.3*np.abs(st[:2,18:31,18:31]).max()); a=np.clip((im/v+.4)/1.4,0,1)*255; I.paste(Image.fromarray(a[::-1].astype(np.uint8)).resize((w,w),Image.NEAREST),(x+j*(w+2),y+13))
    I.save(f,quality=60)
if __name__=='__main__':
    # python3 listy343.py <bukva> <papka> <n na liste> <klyuch uzhe sdelannyh .csv ili -> <vid s|n> <tab.pkl> [chist: tol'ko A,B,V]
    b,p=sys.argv[1],sys.argv[2]; n=int(sys.argv[3]) if len(sys.argv)>3 else 30; ky=sys.argv[4] if len(sys.argv)>4 else '-'; vid=sys.argv[5] if len(sys.argv)>5 else 's'; tab=sys.argv[6] if len(sys.argv)>6 else os.path.dirname(os.path.abspath(__file__))+'/konv/tab.pkl'; os.makedirs(p,exist_ok=True); S,W=KL.tablica(tab); R=S['R']
    W=W[(W.vid==vid)&(W.zn>0)&np.array([('st' in R[i]) for i in W.id])]; bylo={r[2] for r in csv.reader(open(ky))} if ky!='-' else set(); W=W[W.kach.isin(['A','B','V'])] if len(sys.argv)>7 else W; I=sorted(set(W.id)-bylo); np.random.default_rng(343).shuffle(I); K=[]
    for q in range(0,len(I),n): nm=f'{b}{q//n:03d}'; list_(R,I[q:q+n],f'{p}/{nm}.jpg'); K+=[(nm,k+1,i) for k,i in enumerate(I[q:q+n])]
    csv.writer(open(f'{p}/klyuch_{b}.csv','w')).writerows(K); print(len(I),'mest',-(-len(I)//n),'listov',sum(os.path.getsize(f'{p}/{f}') for f in os.listdir(p))//1024,'KB')
