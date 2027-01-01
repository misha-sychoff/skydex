# N335 svyaz335.py <zadanie.json> : polnost'yu svyaznyj poisk po odnoj ili neskol'kim zapisyam pri izvestnom periode; faza orbity v okne, f i a perebirayutsya
# polya: imya,fajly[npy: vremena ot voshodyashchego uzla],P,f1,f2,a0,a1,dfaza(rad),mu,sh,B,gb,por
import sys,json,time,os,numpy as np; sys.path.insert(0,'/content/orb'); import cupy as cp,demod332f as D
Z=json.load(open(sys.argv[1])); cp.get_default_memory_pool().set_limit(size=int(Z.get('gb',3)*2**30)); cp.fft.config.get_plan_cache().set_size(4); VY=f"/content/orb/vy/{Z['imya']}"; os.makedirs(VY,exist_ok=True); fn=f"{VY}/svyaz{Z.get('sfx','')}.jsonl"
T=[np.load(f) for f in Z['fajly']]; est={json.loads(l)['f1'] for l in open(fn)} if os.path.exists(fn) else set(); F=open(fn,'a'); f=Z['f1']; best=[]; t0=time.time(); sh=Z.get('sh',4.); print('fotonov',[len(t) for t in T],'dlina',[round(t[-1]-t[0]) for t in T],flush=True)
while f<Z['f2']-1e-9:
    g=min(f+sh,Z['f2'])
    if f not in est:
        R=D.poisk(T,Z['P'],f,g,Z['a0'],Z['a1'],mu=Z.get('mu',.6),ps0=Z.get('ps0',0.),dps=Z['dfaza'],pad=1.02,kd=1.25,B=Z.get('B'),sohr=Z.get('por')); q=R['maks']; i=int(q[:,0].argmax()); nT=len(T); lg=-q[i,0]/2/np.log(10)+np.log10(R['ntr']) if nT==1 else None
        r=dict(f1=f,f2=g,v=float(q[i,0]),f=float(q[i,1]),a=float(np.hypot(q[i,2],q[i,3])/2/np.pi/q[i,1]),psi=float(np.arctan2(q[i,3],q[i,2])),ntr=R['ntr'],shab=R['shab'],lg=lg,N=R['N'],ur=R['ur'],sek=R['sek']); 
        if Z.get('por'): s=R['sv']; s=s[np.argsort(-s[:,0])][:40]; r['sv']=np.round(s,6).tolist()
        F.write(json.dumps(r)+'\n'); F.flush(); best.append((round(lg,2),round(r['v'],1),round(r['f'],5),round(r['a'],4),round(r['psi'],3)))
        if int(round((f-Z['f1'])/sh))%Z.get('pech',10)==0 or lg<-1: print(time.strftime('%H:%M:%S'),f,best[-1],'shab',R['shab'],'N',R['N'],'sek',round(R['sek'],1),'| luchshie',sorted(best)[:3],flush=True)
    f=g
print('KONEC',sorted(best)[:6],round(time.time()-t0),flush=True)
