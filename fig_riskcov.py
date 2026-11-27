import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':7.5,'axes.edgecolor':'#52514e','axes.linewidth':0.6,
 'xtick.color':'#52514e','ytick.color':'#52514e','axes.labelcolor':'#0b0b0b','text.color':'#0b0b0b'})
SER=[('mu_final',r'$\mu_{\mathrm{final}}$','#2a78d6','-'),('delta',r'$\delta$','#eb6834','--'),('iso','isotonic','#1baf7a',':')]
grid=np.linspace(0.05,1,96)
fig,ax=plt.subplots(2,2,figsize=(5.4,4.0),constrained_layout=True)
for row,n in enumerate(['Diabetes','Banknote']):
    d=pd.read_csv(f'results/oof_{n}_theta0.55.csv')
    base=(d.yhat==0).mean()
    for key,lab,col,ls in SER:
        R=[];Sh=[]
        for sd,g in d.groupby('seed'):
            o=np.lexsort((g.idx.values,-g[key].values)); e=(g.y.values!=g.yhat.values)[o]; z=(g.yhat.values==0)[o]
            k=np.arange(1,len(e)+1); r=np.cumsum(e)/k; s=np.cumsum(z)/k; c=k/len(e)
            R.append(np.interp(grid,c,r)); Sh.append(np.interp(grid,c,s))
        ax[row,0].plot(grid*100,np.mean(R,0),color=col,ls=ls,lw=1.5,label=lab)
        ax[row,1].plot(grid*100,np.mean(Sh,0),color=col,ls=ls,lw=1.5,label=lab)
    ax[row,1].axhline(base,color='#8a8984',lw=0.8,ls=(0,(1,2)))
    ax[row,1].text(7,base-0.02,f'share among all predictions ({base:.2f})',ha='left',va='top',fontsize=7,color='#52514e')
    ax[row,0].set_ylabel('Selective risk'); ax[row,1].set_ylabel(r'Share of $\hat y=0$')
    ax[row,0].set_title(f'{n}: risk–coverage',fontsize=8,loc='left'); ax[row,1].set_title(f'{n}: predicted-class composition',fontsize=8,loc='left')
    ax[row,1].set_ylim(0.4,1.02)
    for a in ax[row]:
        a.grid(True,color='#e6e5e0',lw=0.5); a.set_axisbelow(True); a.set_xlim(5,100)
        for sp in ['top','right']: a.spines[sp].set_visible(False)
for a in ax[1]: a.set_xlabel('Coverage (%)')
ax[0,0].legend(frameon=False,loc='upper left')
fig.savefig('results/fig_risk_coverage.pdf'); fig.savefig('results/fig_risk_coverage.png',dpi=150)
