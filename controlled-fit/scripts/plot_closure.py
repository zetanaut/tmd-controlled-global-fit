"""Render the continuous closure figure from the accompanying numerical table."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1] / 'tables'
data = np.genfromtxt(root/'closure-trajectory.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
truth, fit = data[0], data[1:]
x = fit['accepted']
colors = ['#184e76', '#b44724', '#247858']
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})
fig, axes = plt.subplots(1,3, figsize=(7.0,2.52), layout='constrained')
axes[0].plot(x,fit['chi2_per_point'],color=colors[0],lw=1.7)
axes[0].set(ylabel=r'$\chi^2/N$',title='Noiseless spectra',yscale='log')
axes[0].set_yticks([.01,.03,.1],labels=['0.01','0.03','0.10'])
for xi,label,style in [('0254','0.254','-'),('0410','0.410','--')]:
    for q,c in zip('ud',colors):
        key=f'{q}_x{xi}'
        axes[1].plot(x,100*(fit[key]/truth[key]-1),color=c,ls=style,lw=1.4,label=rf'${q}$, {label}')
axes[1].axhline(0,lw=.6,color='.5')
axes[1].set(ylabel='Peak error (%)',title='Proton at $k_T=0$')
axes[1].legend(frameon=False,fontsize=6,ncol=2,loc='lower right',columnspacing=.7,handlelength=1.4)
for b,c in zip([1,2,4],colors):
    key=f'K_b{b}'
    axes[2].plot(x,fit[key]-truth[key],color=c,lw=1.5,label=str(b))
axes[2].axhline(0,lw=.6,color='.5')
axes[2].set(ylabel=r'$K_{\rm NP}^{\rm fit}-K_{\rm NP}^{\rm input}$',title='Soft evolution')
axes[2].legend(frameon=False,fontsize=7,ncol=3,title=r'$b_T$ (GeV$^{-1}$)',title_fontsize=7,loc='lower right',handlelength=1,columnspacing=.6)
for ax in axes:
    ax.set_xticks([0,900,1800])
    ax.set_xlabel('Accepted updates')
fig.savefig(args.output)
