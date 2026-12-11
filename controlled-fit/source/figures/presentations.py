"""Render the signed b-space ensemble, the matched pion curves and matching weights."""
import os
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

dest = Path(__file__).resolve().parent
stage = (Path(os.environ['TMD_ARCHIVE']) / 'staging/20261207')
impact = stage/'prd-bspace-ensemble-a01'
pion = stage/'prd-pion-full-a01'
blue, orange, green = '#17496b', '#b94d14', '#17694f'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False})

def finish(fig, axes, name):
    for ax in np.ravel(axes):
        ax.grid(axis='y',alpha=.17,lw=.6)
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.03)
    plt.close(fig)

def band(ax,b,values,color,label):
    lower,upper=np.quantile(values,[.16,.84],axis=0)
    ax.fill_between(b,lower,upper,color=color,alpha=.20,lw=0)
    ax.plot(b,values.mean(axis=0),color=color,label=label,lw=1.5)

for directory in (impact,pion):
    assert json.loads(directory.with_suffix('.supervisor.json').read_text())['exit_code']==0
fig,axes=plt.subplots(2,2,sharex=True,figsize=(7.05,3.95),layout='constrained')
rows=[]
for i in range(2):
    with np.load(impact/f'slice{i}.npz') as data:
        b=data['b']; x,z,Q=(float(data[k]) for k in ('x','z','Q'))
        for j,(prefix,scale,axis_label) in enumerate([('proton',x,r'$x\widetilde f_1$'),('pion',z,r'$z\widetilde D_1^{\pi^+}$')]):
            ax=axes[j,i]
            for index,pid in enumerate(data['pids']):
                a=data['full'][:,j,index]
                if pid in (1,2):
                    band(ax,b,a,blue if pid==2 else orange,'u' if pid==2 else 'd')
                qs=np.quantile(a,[.16,.84],axis=0)
                rows.extend(zip([prefix]*len(b),[scale]*len(b),[Q]*len(b),[pid]*len(b),b,
                                a.mean(0),a.std(0,ddof=1),qs[0],qs[1],a.min(0),a.max(0)))
            ax.set_title(f'{"Proton, x" if j==0 else "Positive pion, z"} = {scale:.3f},   Q = {Q:.3f} GeV',fontsize=9)
            if i==0:ax.set_ylabel(axis_label+' [dimensionless]')
            if j==1:ax.set_xlabel(r'$b_T$ [GeV$^{-1}$]')
            ax.set_xlim(0,8)
            ax.set_ylim(bottom=0)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
finish(fig,axes,'impact')
with (dest/'impact-curves.csv').open('w') as f:
    writer=csv.writer(f, lineterminator="\n");writer.writerow(['leg','fraction','Q_GeV','pid','bT_GeV_inv','mean','sd','p16','p84','min','max']);writer.writerows(rows)

with np.load(pion/'ff-0.npz') as f: k=f['k']; central=f['curves']
members=np.stack([np.load(pion/f'ff-{i}.npz')['curves'] for i in range(1,101)])
ql,qh=np.quantile(members,[.16,.84],axis=0)
fig,axes=plt.subplots(1,2,sharex=True,figsize=(6.8,2.55),layout='constrained')
for j,flav in enumerate(('u','d')):
    ax=axes[j]
    ax.fill_between(k,ql[0,j],qh[0,j],color='#96c7b5',alpha=.65,label='FF members, 16th–84th')
    ax.plot(k,central[0,j],color=green,lw=1.6,label='Central FF')
    ax.axhline(0,color='.4',lw=.5);ax.set_title(f'{flav} to positive pion',fontsize=9)
    ax.set_xlabel(r'$k_T$ [GeV]');ax.set_xlim(0,3)
axes[0].set_ylabel(r'$zD_1^{\pi^+}$ [GeV$^{-2}$]')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
finish(fig,axes,'pion-momentum')
with (dest/'pion-percentiles.csv').open('w') as f:
    writer=csv.writer(f, lineterminator="\n");writer.writerow(['slice','flavor','kT_GeV','p16','p84'])
    for i in range(2):
        for j,flav in enumerate(('u','d')):writer.writerows(zip([i]*len(k),[flav]*len(k),k,ql[i,j],qh[i,j]))

fig,axes=plt.subplots(1,2,figsize=(6.8,2.30),layout='constrained')
r=np.linspace(0,.55,301);t=np.clip((r-.15)/.15,0,1)
axes[0].plot(r,1-10*t**3+15*t**4-6*t**5,color=blue,label='DY')
axes[0].plot(r,np.exp(-(r/.34)**8),'--',color=orange,label='SIDIS')
axes[0].axvline(.3,color='0.35',ls=':',lw=.75)
axes[0].set_xlabel(r'$q_T/Q$');axes[0].set_ylabel('Resummed-term weight');axes[0].legend(frameon=False)
q=np.linspace(0,1.4,301);axes[1].plot(q,-np.expm1(-(q/(2/3))**4),color=green)
axes[1].set_ylabel('SIDIS recoil weight');axes[1].set_xlabel(r'$q_T$ [GeV]')
for ax in axes:ax.set_ylim(-.04,1.04)
finish(fig,axes,'matching-weights')

fig,axes=plt.subplots(1,2,figsize=(6.8,2.6),layout='constrained')
with np.load(impact/'slice0.npz') as f:
    b=f['b']; kernel=f['kernel']; fids=list(f['pids'])
    boundary_rows=[]
    for leg,color,ls,name in [(0,blue,'-','Incoming u'),(1,orange,'--','Fragmenting u')]:
        v=f['boundary'][:,leg,fids.index(2)]
        lo,hi=np.quantile(v,[.16,.84],axis=0)
        boundary_rows.extend(zip([name]*len(b),b,v.mean(0),lo,hi))
        axes[0].fill_between(b,lo,hi,color=color,alpha=.20,lw=0)
        axes[0].plot(b,v.mean(0),ls,color=color,label=name)
    with (dest/'boundary-curves.csv').open('w') as stream:
        writer=csv.writer(stream, lineterminator="\n");writer.writerow(['leg_u','bT_GeV_inv','mean','p16','p84']);writer.writerows(boundary_rows)
    axes[0].set_ylabel(r'$F_{\mathrm{NP}}$');axes[0].legend(frameon=False,fontsize=8)
    band(axes[1],b,kernel,green,'')
    axes[1].set_ylabel(r'$K_{\mathrm{NP}}$');axes[1].axhline(0,color='.5',lw=.6)
    with (dest/'soft-kernel.csv').open('w') as stream:
        writer=csv.writer(stream, lineterminator="\n");writer.writerow(['bT_GeV_inv','mean','sd','p16','p84','min','max'])
        writer.writerows(zip(b,kernel.mean(0),kernel.std(0,ddof=1),*np.quantile(kernel,[.16,.84],axis=0),kernel.min(0),kernel.max(0)))
for ax in axes:ax.set_xlabel(r'$b_T$ [GeV$^{-1}$]');ax.set_xlim(0,8)
finish(fig,axes,'boundaries-kernel')
