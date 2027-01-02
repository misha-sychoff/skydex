import numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def list5(R,fn,nc=3,dpi=75):
    n=len(R); nr=-(-n//nc); fig=plt.figure(figsize=(nc*6.4,nr*1.75)); gs=fig.add_gridspec(nr,nc*5,wspace=.08,hspace=.35,left=.01,right=.995,top=.97,bottom=.02)
    for k,r in enumerate(R):
        st=r['st'].astype(float); st=st*np.array(r['stu'])[:,None,None]/127 if 'stu' in r else st; a=(k//nc,(k%nc)*5); s=1.48*np.median(np.abs(st[2]-np.median(st[2])))+1e-6
        for j,im in enumerate(st):
            ax=fig.add_subplot(gs[a[0],a[1]+j]); v=max(6*s,.35*np.abs(st[2][18:31,18:31]).max()) if j==2 else max(6*s,.3*np.abs(st[:2,18:31,18:31]).max()); ax.imshow(im,origin='lower',cmap='gray',vmin=-v*.4,vmax=v); ax.set_xticks([]); ax.set_yticks([])
            if j==0: ax.set_title(f"{k+1}) {r['id']} {r['ra']:.4f} {r['de']:+.4f} S{r['Sl']:.0f} sh{r['sh']:.2f} T{np.nanmax(r['Tb']):.0f}",fontsize=6.3,loc='left')
        ax=fig.add_subplot(gs[a[0],a[1]+3:a[1]+5]); t,b,g_,f,w=r['kr']; f=np.nan_to_num(f.astype(float)); T=np.maximum(r['Tb'][b],1e-3); w=w.astype(float)
        for c_,col in zip(range(5),('tab:green','tab:red','tab:orange','tab:brown','k')): q=(b==c_)&(w>0)&(T>3)&(1/np.maximum(w,1e-9)<.4*T); ax.errorbar(t[q]-55000,1+f[q]/T[q],1/w[q]/T[q],fmt='.',ms=3,lw=.6,color=col)
        ax.axvspan(r['t0']-55000,r['t1']-55000,color='c',alpha=.25); ax.axhline(1,color='.6',lw=.5); ax.tick_params(labelsize=6)
    fig.savefig(fn,dpi=dpi); plt.close(fig); return open(fn,'rb').read()
