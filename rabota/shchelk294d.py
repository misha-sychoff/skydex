# N294 versiya d (2027-01-01): to zhe, no na processore: 4 otschyota x 4 kanala skladyvayutsya (1,4 ms, 1,46 MGc), chtoby iskat' bez videokarty
# python3 shchelk294d.py <spisok.json> <vyhod> <chitatelej> <nitej> <porog> <D> <nomer> <iz skol'kih>
import sys,os,json,time,uuid,threading,queue; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import shchelk294c as C; from shchelk294c import *
C.BLK=512; SL=4; SHD='/dev/shm/m294d/'
def szhat(x,hd):
    T,nf=x.shape; T=T//SL*SL; n4=nf//SL*SL; y=np.zeros((T//SL,n4//SL),np.int16)
    for a in range(0,T,SL*4096):
        q=x[a:a+SL*4096,:n4]; q=q[:len(q)//SL*SL]; y[a//SL:a//SL+len(q)//SL]=q.reshape(-1,SL,n4).sum(1,dtype=np.uint16).reshape(-1,n4//SL,SL).sum(2)
    h=dict(hd); h['fch1']=hd['fch1']+hd['foff']*(SL-1)/2; h['foff']=hd['foff']*SL; h['tsamp']=hd['tsamp']*SL; return y,h
def chtec_d(z):
    t0=time.time()
    try:
        b=skachat(z['url'],z.get('nit',6))
        if b is None: return z,None,None,'skach'
        t1=time.time(); n=len(b); x,hd=razobrat(b); del b; x,hd=szhat(x,hd); f=SHD+uuid.uuid4().hex+'.npy'
        while len(os.listdir(SHD))>8: time.sleep(.2)
        np.save(f,x); hd['sek']=(round(t1-t0,1),round(time.time()-t1,1)); hd['gb']=n/1e9; return z,f,hd,''
    except Exception as e: return z,None,None,repr(e)[:120]
if __name__=='__main__':
    from multiprocessing import get_context
    L=json.load(open(sys.argv[1])); vy=sys.argv[2]; P=int(sys.argv[3]); nit=int(sys.argv[4]); por=float(sys.argv[5]); D_=int(sys.argv[6]); k0,kn=int(sys.argv[7]),int(sys.argv[8]); os.makedirs(SHD,exist_ok=True); os.makedirs(vy,exist_ok=True); torch.set_num_threads(int(os.environ.get('NIT','4')))
    got={l.split()[0] for l in open(vy+'/gotovo')} if os.path.exists(vy+'/gotovo') else set(); L=[dict(z,nit=nit) for z in L[k0::kn] if str(z['id']) not in got]; G=open(vy+'/gotovo','a'); J=open(vy+'/sob.jsonl','a'); Q=queue.Queue(2); R=Poisk('cpu',D=D_,por=por)
    def zagr():
        with get_context('spawn').Pool(P,maxtasksperchild=40) as p:
            for r in p.imap_unordered(chtec_d,L): Q.put(r)
        Q.put(None)
    threading.Thread(target=zagr,daemon=True).start(); t0=time.time(); n=0; gb=0; tg=0; er=0; FTs=[]; DTs=[]; KL=[]; nk_=0
    def slit():
        global FTs,DTs,KL,nk_
        if FTs: nk_+=1; np.savez_compressed(f'{vy}/kus_{int(t0)}_{nk_}.npz',FT=np.stack(FTs),DT=np.stack(DTs),k=json.dumps(KL)); FTs=[]; DTs=[]; KL=[]
    while True:
        r=Q.get()
        if r is None or os.path.exists(vy+'/STOP'): break
        z,f,hd,e=r; n+=1
        if f is None: er+=1; G.write(str(z['id'])+' '+e.replace(' ','_')+'\n'); G.flush(); print('OSHIBKA',z['id'],e,flush=True); continue
        x=np.load(f); os.remove(f); t1=time.time()
        try:
            V,Cc,inf,PR=R(x,hd); J.write(json.dumps(dict(id=z['id'],cel=z.get('cel'),mjd=hd['tstart'],fch1=hd['fch1'],**inf,sob=V,per=PR))+'\n'); J.flush()
            for k,(a,b) in enumerate(Cc): KL.append((z['id'],k)); FTs.append(a); DTs.append(b)
        except Exception as e: import traceback; traceback.print_exc(); er+=1
        G.write(str(z['id'])+'\n'); G.flush(); gb+=hd['gb']; tg+=time.time()-t1
        if len(FTs)>4000: slit()
        if n%10==0 or n<6: d=time.time()-t0; print(time.strftime('%H:%M:%S',time.gmtime()),n,'iz',len(L),'osh',er,'GB %.0f'%gb,'%.0f MB/s'%(gb*1e3/d),'schet %.1f s'%(tg/n),inf.get('sek'),'chitatel',hd['sek'],'ostalos ch %.1f'%(d/n*(len(L)-n)/3600),z.get('cel'),'sob',inf['vsego'],inf['plyus'],inf['razn'],[(q['sn'],q['dm']) for q in V[:2]],'per',PR[0] if PR else '',flush=True)
    slit(); print('KONEC',flush=True)
