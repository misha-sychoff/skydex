# N336 svoj336.py <processov> <sfx> [kvartaly,...] [max zvyozd] : povtoryaet li zvezda samu sebya. Otbelennaya avtokorrelyaciya vsej krivoj (int8 iz kep336) na vseh sdvigah ot 2 sutok
import numpy as np,json,sys,os,time; from multiprocessing import get_context; import scipy.fft as sf; from scipy.ndimage import median_filter,uniform_filter1d
O='/content/kep/'
def zagr(gg):
    global GR,M,C0,NT,IX,KIC
    GR=json.load(open(O+'gr.json')); C0=min(GR[g]['c0'] for g in gg); NT=max(GR[g]['c0']+GR[g]['nc'] for g in gg)-C0; M={}; D={}
    for g in gg:
        m=np.load(f'{O}{g}_m.npy'); M[g]=np.memmap(f'{O}{g}.i8',np.int8,'r',shape=(GR[g]['n'],GR[g]['nc']))
        for i in np.flatnonzero(m['ok']>0): D.setdefault(int(m['kic'][i]),[]).append((g,int(i)))
    KIC=np.array(sorted(D)); IX=[D[k] for k in KIC]
def krivaya(k,obr=5.):
    """-> x (sigmy, obrezano na +-obr), maska; kraya posle pereryvov vyrezany"""
    x=np.zeros(NT,np.float32); w=np.zeros(NT,bool)
    for g,i in IX[k]:
        z=np.asarray(M[g][i]); ok=z!=-128; b=np.diff(np.r_[0,(~ok).astype(np.int8),0]); a=np.flatnonzero(b==1); e=np.flatnonzero(b==-1); ok=ok.copy(); ok[:25]=False; ok[-13:]=False
        for q,r in zip(a,e):
            if r-q>=4: ok[max(0,q-12):q]=False; ok[r:r+25]=False
        if ok.sum()<300: continue
        v=np.clip(z[ok]*.25,-obr,obr); o=GR[g]['c0']-C0; y=np.zeros(len(z),np.float32); y[ok]=v-v.mean(); x[o:o+len(z)]=y; w[o:o+len(z)]=ok
    return x,w
def belyj(x,NF,kl=2.5,sh=256):
    """spektr, podelennyj na sglazhennuyu moshchnost'; linii obrezany do kl amplitud"""
    F=sf.rfft(x,NF); P=F.real**2+F.imag**2; n=len(P)//sh; md=np.median(P[:n*sh].reshape(n,sh),1)/.693; c=(np.arange(n)+.5)*sh; S=np.interp(np.arange(len(P)),c,np.maximum(md,1e-9*md.max())); A=F/np.sqrt(S); q=np.abs(A); return A*np.minimum(1.,kl/np.maximum(q,1e-9))
def odna(k):
    x,w=krivaya(k); n=int(w.sum())
    if n<3000: return None
    NF=sf.next_fast_len(2*NT,True); A=belyj(x,NF); R=sf.irfft(A.real**2+A.imag**2,NF)[:NT]; N=np.round(sf.irfft(np.abs(sf.rfft(w.astype(np.float32),NF))**2,NF)[:NT]); z=np.where(N>1500,R/R[0]*n/np.sqrt(np.maximum(N,1)),0.); z[:LM]=0; q=np.abs(z[z!=0]); 
    if len(q)<1000: return None
    z/=1.4826*np.median(q); O_=[]; y=z.copy(); nb=int((z>6).sum())
    for _ in range(4): j=int(y.argmax()); O_+=[float(y[j]),j]; y[max(0,j-4):j+5]=0
    return (int(KIC[k]),n,len(IX[k]),nb,float(-z.min()),*O_)
LM=1468
if __name__=='__main__':
    NP=int(sys.argv[1]); sfx=sys.argv[2]; GR=json.load(open(O+'gr.json')); gg=sys.argv[3].split(',') if len(sys.argv)>3 and sys.argv[3]!='vse' else sorted(GR); zagr(gg); ii=np.arange(len(KIC)); 
    if len(sys.argv)>4: ii=np.random.default_rng(0).permutation(ii)[:int(sys.argv[4])]
    print('zvyozd',len(KIC),'v rabote',len(ii),'kadrov',NT,'kvartalov',len(gg),flush=True); t0=time.time(); R=[]
    with get_context('fork').Pool(NP) as p:
        for a,r in enumerate(p.imap_unordered(odna,ii,chunksize=50),1):
            if r: R.append(r)
            if a%20000==0: print(time.strftime('%H:%M:%S',time.gmtime()),a,len(ii),round(time.time()-t0),'s',flush=True)
    R=np.array(R); np.save(f'{O}svoj_{sfx}.npy',R); s=R[:,5]; print('KONEC',len(R),'bol\'she 6,7,8,10,15 sigm',[int((s>v).sum()) for v in (6,7,8,10,15)],'iz nih s <=3 pikami >6',[int(((s>v)&(R[:,3]<=6)).sum()) for v in (6,7,8,10,15)],'otricatel\'nyh >7',int((R[:,4]>7).sum()),round(time.time()-t0),'s',flush=True)
