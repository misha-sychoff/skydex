# PRAVKA Fable 2.01.2027: posle konca modeli sncosmo (u salt3 eto +50 sut pokoya) potok bol'she ne zamorazhivaetsya do +260 sut, a padaet (funkciya hvost). Edinicy i mnozhiteli (1+z) provereny, oshibok net.

# N343 shab343.py : setka obrazcov krivyh bleska v polosah Pan-STARRS (mkYan): tipy sverhnovyh iz sncosmo i prostye modeli ostal'nogo. python3 shab343.py -> shab.npz
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(k,'1')
import sncosmo,numpy as np,time,warnings; warnings.filterwarnings('ignore')
B=['ps1::'+b for b in 'grizy']; Z=np.array([.004,.008,.012,.02,.03,.04,.05,.065,.08,.1,.12,.145,.17,.2,.235,.27,.31,.35,.4,.45,.5,.57,.65,.75,.9,1.05,1.25,1.5]); PH=np.arange(-45,261.); c=299792.458
zs=np.linspace(0,2,4001); e=np.sqrt(.3*(1+zs)**3+.7); D=np.r_[0,np.cumsum((1/e[1:]+1/e[:-1])/2*(zs[1]-zs[0]))]*c/70; dl=lambda z: np.interp(z,zs,D)*(1+z)
BP=[sncosmo.get_bandpass(b) for b in B]; RB=sncosmo.get_bandpass('ps1::r')
L=[('salt3',dict(x1=x,c=q),f'Ia x{x} c{q}',-19.35,.35) for x,q in ((-2.,0.),(-1.,0.),(0.,0.),(1.,0.),(2.,0.),(0.,.15),(0.,.35))]+[('nugent-sn91bg',{},'Ia-91bg',-17.9,.5),('nugent-sn91t',{},'Ia-91t',-19.6,.4)]
for n,t,M,s in (('1999em','II',-16.9,1.),('2004et','II',-17.,1.),('2013ej','II',-17.3,1.),('2012aw','II',-17.,1.),('2009ib','II',-16.3,1.),('2013fs','II',-17.5,1.),('2013by','II',-18.,1.),('2016bkv','II',-15.5,1.),('2005gi','',0,0),('1987a','II-87A',-16.,1.),('1993j','IIb',-17.4,.9),('2011dh','IIb',-17.2,.9),('2008ax','IIb',-17.3,.9),('2011fu','IIb',-17.8,.9),('2013df','IIb',-17.1,.9),('2009jf','Ib',-17.8,.9),('iptf13bvn','Ib',-17.1,.9),('2005hg','Ib',-17.9,.9),('1994i','Ic',-17.5,.9),('2007gr','Ic',-17.3,.9),('2011bm','Ic',-18.3,.9),('2004aw','Ic',-17.9,.9),('1998bw','Ic-BL',-18.9,.8),('2006aj','Ic-BL',-18.6,.8),('2009bb','Ic-BL',-18.5,.8),('2002ap','Ic-BL',-17.4,.8),('2009ip','IIn',-18.,1.3),('2011ht','IIn',-17.2,1.3),('2006aa','IIn',-18.2,1.3),('2010al','IIn',-19.,1.3),('2007pk','IIn',-18.5,1.3)):
    if t: L.append((f'v19-{n}-corr',{},f'{t} {n}',M,s))
L.append(('nugent-sn2n',{},'IIn nugent',-18.8,1.3))
def hvost(y,t_pok,p1,spad=.0098):
    """y[faza,5] - potoki, t_pok - faza v sisteme pokoya, p1 - konec modeli. Posle konca modeli blesk padaet (po umolchaniyu 0.0098 zv.vel. v sutki pokoya, raspad kobal'ta; esli poslednie 10 sutok modeli padayut bystree - s ih skorost'yu, no ne bystree 0.1), a ne stoit na meste"""
    k=t_pok<=p1; pz=t_pok>p1
    if not k.any() or not pz.any(): return y
    i1=np.flatnonzero(k)[-1]; i0=np.flatnonzero(k&(t_pok>=t_pok[i1]-10.))[0]; y=y.copy()
    for b in range(y.shape[1]):
        f1,f0=y[i1,b],y[i0,b]; s=spad
        if f1>0 and f0>f1 and t_pok[i1]>t_pok[i0]: s=float(np.clip(2.5*np.log10(f0/f1)/(t_pok[i1]-t_pok[i0]),spad,.1))
        y[pz,b]=max(f1,0.)*10**(-.4*s*(t_pok[pz]-t_pok[i1]))
    return y
def obr(src,par,M0):
    """potoki F[z,faza,polosa]; absolyutnyj blesk v polose r pokoya = M0 v maksimume"""
    m=sncosmo.Model(source=src); m.set(**par); m.set(z=0.,t0=0.); p0,p1=m.source.minphase(),m.source.maxphase(); ph=np.arange(max(p0,-30),min(p1,80),1.); f=m.bandflux('ps1::r',ph,zp=25.,zpsys='ab'); tm=ph[np.argmax(f)]; A=10**(-.4*(M0-23.9))/(f.max()*10**(-.4*(25-23.9))); O=np.zeros((len(Z),len(PH),5),np.float32)
    for i,z in enumerate(Z):
        m.set(z=z,t0=0.); t=PH+tm*(1+z); k=(t/(1+z)>=p0)&(t/(1+z)<=p1)
        for b in range(5):
            try: y=m.bandflux(B[b],t[k],zp=23.9,zpsys='ab'); O[i,k,b]=np.nan_to_num(y)
            except Exception: O[i,:,b]=np.nan
        O[i]=hvost(O[i],t/(1+z),p1)   # PRAVKA: bylo 'posle konca modeli potok postoyanen do +260 sut'
        O[i]*=A*(1e-5/dl(z))**2   # mnozhitel' 1/(1+z) v f_lambda sncosmo stavit sam
    return O
def cher(T,lam): x=1.4388e8/(lam*np.maximum(T,300.)); return 1/(lam**3*(np.expm1(np.minimum(x,600))))   # f_nu chernogo tela (otn.)
LE=np.array([4866,6215,7545,8679,9633.]); 
def telo(fL,fT,M0,fz=True,duv=0.):
    """chernoe telo: L(t) - svetimost' v polose r pokoya otn., T(t); M0 - abs. blesk r v maksimume. bez rasstoyaniya (fz=False): potok otnositel'nyj, z=0"""
    O=np.zeros((len(Z),len(PH),5),np.float32)
    for i,z in enumerate(Z):
        t=PH/(1+z); l=fL(t); T=fT(t)
        for b in range(5):
            w=LE[b]/(1+z); s=cher(T,w)/cher(T,6215.); 
            if duv and w<3000: s=s*np.exp(-duv*(3000-w)/1000.)
            O[i,:,b]=l*s*10**(-.4*(M0-23.9))*(1e-5/dl(z))**2*(1+z)
    return O
v=lambda t,a,b: np.where(t<0,np.exp(-.5*(t/a)**2),np.exp(-np.maximum(t,0)/b))
S=[]
for r,d in ((12,20),(20,35),(30,55),(45,90)): S.append((f'SLSN {r}/{d}',telo(lambda t:v(t,r,d),lambda t:np.clip(13500-110*t,6000,20000),-21.3,duv=.9),-21.3,.7))
for r,d in ((10,25),(18,45),(25,80)):
    for T in (14000,25000): S.append((f'TDE {r}/{d} {T//1000}k',telo(lambda t:v(t,r,d),lambda t:0*t+T,-19.3),-19.3,1.1))
for r,d in ((1.3,2.5),(2.,4.),(3.,7.),(4.,10.)): S.append((f'bystraya golubaya {d}',telo(lambda t:v(t,r,d),lambda t:np.clip(26000-1200*np.maximum(t,0),12000,30000),-19.5),-19.5,1.3))
for d in (1.,2.): S.append((f'kilonova {d}',telo(lambda t:v(t,.7,d),lambda t:np.clip(8000*np.maximum(t+1,.3)**-.5,2500,12000),-15.5),-15.5,1.))
K=[]   # z=0: karlikovye novye i krasnye peremennye: odna stroka z, bez apriornogo bleska
for pl in (4,8,12,16,21,28):
    for T in (9000,13000): K.append((f'karlikovaya novaya {pl}d {T//1000}k',telo(lambda t:np.where((t>=0)&(t<=pl),10**(-.4*.09*t),np.where(t<0,10**(.4*3.5*t),10**(-.4*(.09*pl+1.4*(t-pl))))),lambda t:0*t+T,0)[:1]))
for w in (30,60,100):
    for T in (2600,3300): K.append((f'krasnaya peremennaya {w}d',telo(lambda t:np.exp(-.5*(t/w)**2),lambda t:0*t+T,0)[:1]))
for w in (8,20,45,90):
    for T in (6000,10000,20000): K.append((f'goluboe yadro/drugoe {w}d {T//1000}k',telo(lambda t:np.exp(-.5*(t/w)**2),lambda t:0*t+T,0)[:1]))
t0=time.time(); F=[];I=[]
for s,p,n,M,sg in L:
    try: o=obr(s,p,M); F.append(o); I.append((n,M,sg)); print(n,np.nanmax(o[9]).round(2),np.isnan(o).any((1,2)).sum(),round(time.time()-t0),flush=True)
    except Exception as ex: print('NET',s,repr(ex)[:150],flush=True)
for n,o,M,sg in S: F.append(o); I.append((n,M,sg)); print(n,o[9].max().round(2))
F=np.stack(F); K_=np.stack([o[0] for n,o in K]); K_=K_/K_.max((1,2),keepdims=True); np.savez_compressed('shab.npz',F=F.astype(np.float32),K=K_.astype(np.float32),Z=Z,PH=PH,im=[a[0] for a in I],M=[a[1] for a in I],sg=[a[2] for a in I],imk=[n for n,o in K]); print('KONEC',F.shape,K_.shape,round(time.time()-t0),'s')
