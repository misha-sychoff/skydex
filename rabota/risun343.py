
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def list4(W,S,fn,nc=3,dpi=75):
    n=len(W); nr=-(-n//nc); fig=plt.figure(figsize=(nc*6.4,nr*1.75)); gs=fig.add_gridspec(nr,nc*5,wspace=.08,hspace=.35,left=.01,right=.995,top=.985,bottom=.015)
    for k,r in enumerate(W.itertuples()):
        R=S['R'][r.id]; R.setdefault('st',np.zeros((3,49,49),np.int8)); R.setdefault('stu',[1.,1.,1.]); st=R['st'].astype(float)*np.array(R['stu'])[:,None,None]/127; a=(k//nc,(k%nc)*5); s=1.48*np.median(np.abs(st[2]-np.median(st[2])))+1e-6
        for j,im in enumerate(st):
            ax=fig.add_subplot(gs[a[0],a[1]+j]); v=max(6*s,.35*np.abs(st[2][18:31,18:31]).max()) if j==2 else max(6*s,.3*np.abs(st[:2,18:31,18:31]).max()); ax.imshow(im,origin='lower',cmap='gray',vmin=-v*.4,vmax=v); ax.set_xticks([]); ax.set_yticks([])
            if j==0: ax.set_title(f"{k+1}) {r.id} {r.ra1:.4f} {r.de1:+.4f} m{r.mmax:.1f}{r.cmax} P{r.P:.2f} {r.kl} {r.kach} n{r.nochej}p{r.polozh} {r.chip}",fontsize=6.3,loc='left')
        ax=fig.add_subplot(gs[a[0],a[1]+3:a[1]+5]); kr=R.get('kr')
        if R['vid']=='n' or kr is None:
            kd=sorted(R['kad']); ax.text(.02,.5,f"t={r.tluch:.3f} gal {r.hm:.1f} d{r.hd:.1f} P{r.hP:.3f}\n"+' '.join(f"{x[1]}{(x[0]-kd[0][0])*1440:.0f}m {x[2]:.0f}±{x[3]:.1f}" for x in kd[:6])+f"\ndvizh {r.sk:.2f}/ch z{r.zs:.1f}  vneS {r.vneS:.1f}",fontsize=7.5,transform=ax.transAxes); ax.set_axis_off(); continue
        t,b,g_,f,w=kr; f=np.nan_to_num(f.astype(float))*R['zn']; w=w.astype(float)
        for c_,col in zip(range(5),('tab:green','tab:red','tab:orange','tab:brown','k')): u=(b==c_)&(w>0)&(1/np.maximum(w,1e-9)<max(25,1.2*abs(r.F))); ax.errorbar(t[u]-55000,f[u],1/w[u],fmt='.',ms=3,lw=.6,color=col)
        ax.axvspan(R['t0']-55000,R['t1']-55000,color='c',alpha=.25); ax.axhline(0,color='.6',lw=.5); ax.tick_params(labelsize=6); ax.set_title(f"gal {r.hm:.1f} d{r.hd:.1f} P{r.hP:.3f} vneS{r.vneS:.0f} G{r.gg:.1f} pm{r.gpms:.0f}",fontsize=6.3,loc='right')
    fig.savefig(fn,dpi=dpi); plt.close(fig); return open(fn,'rb').read()
