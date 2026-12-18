import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
  'axes.edgecolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','axes.labelcolor':'#191919',
  'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'savefig.bbox':'tight','savefig.dpi':300})
BLUE,ORANGE,AQUA,GREY='#257de0','#f47230','#00b894','#666666'
rng=np.random.default_rng(20261213)
def root(f,a,b):
    for _ in range(80):
        c=(a+b)/2
        if f(c)>0: b=c
        else: a=c
    return (a+b)/2
def target(y,rule,q=0.9):
    m=y.mean()
    for _ in range(300):
        r=m-y; qp=np.quantile(r[r>0],q); qn=np.quantile(-r[r<0],q)
        cp,cn={'own':(qp,qn),'cross':(qn,qp),'sym':(np.quantile(np.abs(r),q),)*2}[rule]
        mn=root(lambda t:np.clip(t-y,-cn,cp).mean(),y.min(),y.max())
        if abs(mn-m)<1e-8: m=mn;break
        m=mn
    r=m-y
    return dict(m=m,cp=cp,cn=cn,clip_long=float(np.mean(r<-cn)),clip_short=float(np.mean(r>cp)))
def scale(z): return (z-np.median(z))*1.349/(np.quantile(z,.75)-np.quantile(z,.25))
N=400000; out={'lognormal_grid':{},'v6':{}}
sig=[0.25,0.5,0.75,1.0,1.25,1.5]
for s in sig:
    y=scale(rng.lognormal(0,s,N)); out['lognormal_grid'][s]=dict(mean=float(y.mean()),**{k:target(y,k) for k in ['own','cross','sym']})
gens={'Gamma(0.5)':lambda n:rng.gamma(0.5,1,n),'Weibull(0.7)':lambda n:rng.weibull(0.7,n),
 'Lognormal(1.25)':lambda n:rng.lognormal(0,1.25,n),'Burr XII(2,1)':lambda n:((1-rng.random(n))**(-1.0)-1)**0.5}
for k,g in gens.items():
    y=scale(g(N)); out['v6'][k]=dict(mean=float(y.mean()),**{r:target(y,r) for r in ['own','cross','sym']})
json.dump(out,open('/mnt/project-files/paper/figures/population_targets.json','w'),indent=1,default=float)
for k,v in out['v6'].items():
    print(f"{k:16} mean {v['mean']:.2f} | own m {v['own']['m']:.2f} cp {v['own']['cp']:.2f} cn {v['own']['cn']:.2f} clip {v['own']['clip_long']:.3f} | cross m {v['cross']['m']:.2f} cp {v['cross']['cp']:.2f} cn {v['cross']['cn']:.2f} clip {v['cross']['clip_long']:.3f} | sym {v['sym']['m']:.2f}")
# ---- Figure 1: loss and score, lognormal(1.25) fixed-point thresholds
L=out['v6']['Lognormal(1.25)']; r=np.linspace(-8,8,801)
def rho(r,cp,cn): p=np.clip(r,-cn,cp); return r*p-0.5*p**2
fig,ax=plt.subplots(1,2,figsize=(6.6,2.5))
for rule,col,ls,lab in [('own',ORANGE,'--','Own-side (ASAME)'),('cross',BLUE,'-','Cross-side (ASAME-X)')]:
    cp,cn=L[rule]['cp'],L[rule]['cn']
    ax[0].plot(r,rho(r,cp,cn),color=col,ls=ls,lw=2,label=lab)
    ax[1].plot(r,np.clip(r,-cn,cp),color=col,ls=ls,lw=2,label=lab)
ax[0].plot(r,0.5*r**2,color=GREY,lw=1,ls=':',label='Squared error')
ax[0].set_ylim(0,30); ax[0].set_xlabel(r'Residual $r=\hat y-y$'); ax[0].set_ylabel(r'$\rho_A(r)$'); ax[0].set_title('(a) Loss',loc='left')
ax[1].set_xlabel(r'Residual $r=\hat y-y$'); ax[1].set_ylabel(r'$\psi_A(r)$'); ax[1].set_title('(b) Score',loc='left')
ax[1].axvspan(-8,0,color='#f2f2f2',zorder=0); ax[1].text(-7.6,5.3,'long-tail side\n(y far above fit)',fontsize=7,color=GREY,va='top')
ax[0].legend(frameon=False,fontsize=7,loc='upper center')
fig.savefig('/mnt/project-files/paper/figures/Fig1_loss_score.pdf'); fig.savefig('/mnt/project-files/paper/figures/Fig1_loss_score.png'); plt.close(fig)
# ---- Figure 2: target and clipped fraction vs sigma
G=out['lognormal_grid']
fig,ax=plt.subplots(1,2,figsize=(7.0,2.6),gridspec_kw=dict(wspace=0.55))
ax[0].plot(sig,[G[s]['mean'] for s in sig],color=GREY,lw=1,ls=':',marker='o',ms=3)
ax[0].text(sig[-1]+0.03,G[sig[-1]]['mean'],'mean',fontsize=7,color=GREY,va='center')
for rule,col,ls,lab in [('own',ORANGE,'--','own-side'),('sym',AQUA,'-.','symmetric'),('cross',BLUE,'-','cross-side')]:
    ys=[G[s][rule]['m'] for s in sig]; ax[0].plot(sig,ys,color=col,ls=ls,lw=2,marker='o',ms=4)
    ax[0].text(sig[-1]+0.03,ys[-1],lab,fontsize=7,color='#191919',va='center')
ax[0].axhline(0,color='#191919',lw=0.8); ax[0].set_ylim(-0.12,1.25); ax[0].text(0.95,-0.09,'median of noise ($f_0$)',fontsize=7,color=GREY)
ax[0].set_xlabel(r'Lognormal shape $\sigma$'); ax[0].set_ylabel(r'Population target $m^*$'); ax[0].set_title('(a) Target functional',loc='left'); ax[0].set_xlim(0.2,1.85)
for rule,col,ls,lab in [('own',ORANGE,'--','own-side'),('cross',BLUE,'-','cross-side')]:
    ys=[100*G[s][rule]['clip_long'] for s in sig]; ax[1].plot(sig,ys,color=col,ls=ls,lw=2,marker='o',ms=4)
    ax[1].text(sig[-1]+0.03,ys[-1],lab,fontsize=7,color='#191919',va='center')
ax[1].set_ylim(0,32); ax[1].set_xlim(0.2,1.85)
ax[1].set_xlabel(r'Lognormal shape $\sigma$'); ax[1].set_ylabel('Clipped on long-tail side (%)'); ax[1].set_title('(b) Share of observations clipped',loc='left')
fig.text(0.0,-0.12,'Monte Carlo fixed-point computation (4 x 10^5 draws per point, q = 0.90); no models trained.',fontsize=6.5,color=GREY)
fig.savefig('/mnt/project-files/paper/figures/Fig2_threshold_rules.pdf'); fig.savefig('/mnt/project-files/paper/figures/Fig2_threshold_rules.png'); plt.close(fig)
for s in sig: print(s, {k:round(G[s][k]['m'],3) if k!='mean' else round(G[s][k],3) for k in G[s]})
