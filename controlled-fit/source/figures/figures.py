"""Rebuild the manuscript figures and derived tables from the preserved pilot."""
import os
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

dest=Path(__file__).resolve().parent
stage=(Path(os.environ['TMD_ARCHIVE']) / 'staging')
day=stage/'20261201'
starts=stage/'20261204/uds-published-compare-a01'
pubdir=stage/'20261204/proton-published-grids'
expdir=day/'uds-exp-paired-fullkt-dec03-a01'
coldir=stage/'20261207/prd-member-pilot-a01'
meta=json.loads((coldir/'completion.json').read_text())
info=json.loads((starts/'result.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'xtick.labelsize':8,'ytick.labelsize':8})
blue,orange,green,purple='#17496b','#ba4c14','#167359','#83559c'
def export(fig,axes,name):
    for ax in np.ravel(axes):
        ax.grid(axis='y',alpha=.16,lw=.5)
        ax.tick_params(length=3)
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
def write(name,header,rows):
    with (dest/name).open('w') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def member(leg,m):
    with np.load(coldir/f'{leg}-{m}.npz') as d:return d['curves']
pdf=np.stack([member('pdf',m) for m in range(1,65)])
pdfsd=np.sqrt(np.sum((pdf[::2]-pdf[1::2])**2,axis=0))/2
pion=stage/'20261207/prd-pion-full-a01'
all_pion=json.loads((pion/'completion.json').read_text())['ff_members']
assert all_pion==list(range(1,101))
ff=np.stack([np.load(pion/f'ff-{m}.npz')['curves'] for m in all_pion])
for m in meta['ff_members']:
    np.testing.assert_array_equal(ff[m-1],member('ff',m))
ffsd=ff.std(axis=0,ddof=1)
pc=member('pdf',0);fc=member('ff',0); kc=np.asarray(meta['k'])
pub=[np.genfromtxt(pubdir/file,delimiter=',',names=True) for file in ('PV17_grid_pdf.csv','MAP22_grids_PDF_N3LL.csv')]
fig,aa=plt.subplots(2,2,figsize=(7.05,3.9),sharex=True,layout='constrained')
fig2,bb=plt.subplots(2,2,figsize=(7.05,3.85),sharex=True,layout='constrained')
rows=[];colrows=[]
for i,sl in enumerate(info['slices']):
    x,Q=sl['x'],sl['Q']; z=(.334425,.336851)[i]
    with np.load(starts/f'slice{i}.npz') as a, np.load(expdir/f'paired-shifts-slice{i}.npz') as e:
        k=a['k'];np.testing.assert_array_equal(k,e['kT_GeV'])
        np.testing.assert_array_equal(e['flavors'],['u','d'])
        for j,fl in enumerate(('u','d')):
            g=a['xf'][:,j];avg=g.mean(0);sd=g.std(0,ddof=1)
            ex=[e[s][:,j].std(0,ddof=1) for s in ('MC10','MC18')]
            ax=aa[i,j]; ax2=bb[i,j]
            ax.fill_between(k,g.min(0),g.max(0),color='#adc6d6',label='22-start range')
            ax.plot(k,avg,color=blue,label='22-start mean')
            for data,label,c,ls in zip(pub,['PV17','MAPTMD22'],[orange,green],['--','-.']):
                s=data[(data['x']==x)&(data['Q']==Q)];np.testing.assert_array_equal(s['kT'],k)
                ax.plot(k,s[fl],ls,color=c,label=label,lw=1.4)
            for xx,yy,col,ls,label in [(k,sd,blue,'-','Starts'),(k,ex[0],orange,'--',r'Exp. (typical $u$)'),
                    (k,ex[1],green,'-.',r'Exp. (lower $u$)'),(kc,pdfsd[i,j],purple,':','PDF')]:
                ax2.plot(xx,yy,ls,color=col,label=label,lw=1.65)
            for axis in (ax,ax2):
                axis.set_title(f'{fl} quark,   x = {x:.3f},   Q = {Q:.2f} GeV',fontsize=9)
                if i==1: axis.set_xlabel(r'$k_T$ [GeV]')
            ax.set_xlim(0,3);ax.axhline(0,color='.45',lw=.55);ax2.set_xlim(0,1)
            if j==0:
                ax.set_ylabel(r'$xf_1$ [GeV$^{-2}$]');ax2.set_ylabel(r'Width [GeV$^{-2}$]')
            rows.extend([x,Q,fl,t,avg[h],sd[h],ex[0][h],ex[1][h]] for h,t in enumerate(k))
            colrows.extend([x,z,Q,fl,t,pc[i,j,h],pdfsd[i,j,h],fc[i,j,h],ffsd[i,j,h]] for h,t in enumerate(kc))
            print(x,fl,'mean/start/exp exp/PDF central SD/FF central SD',avg[0],sd[0],ex[0][0],ex[1][0],pc[i,j,0],pdfsd[i,j,0],fc[i,j,0],ffsd[i,j,0])
for f,axes,name in [(fig,aa,'proton'),(fig2,bb,'widths')]:
    f.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    export(f,axes,name)
write('proton-curves.csv',['x','Q_GeV','flavor','kT_GeV','start_mean','start_sd','exp_sd_MC10','exp_sd_MC18'],rows)
write('collinear-curves.csv',['x','z','Q_GeV','flavor','partonic_kT_GeV','central_xf','PDF_Hessian_width','central_zD','pion_FF_sample_sd'],colrows)
with np.load(day/'uds-exp-replica-paired-dec03-a01/draw-000.npz') as f:y=f['data']; ids=f['row_ids']
with np.load(day/'uds-exp-quick-obs-dec03-a01/MC10.npz') as f:pred=f['pred'];sigma=f['sigma']
np.testing.assert_allclose(pred,np.load(info['selection']['MC10']['point'])['prediction'],rtol=1e-8,atol=1e-48)
r=(y-pred)/sigma
groups=['HERMES','COMPASS','E288','E605','CDF','D0']
covered=np.zeros(len(y),int);fig,ax=plt.subplots(figsize=(3.33,2.17),layout='constrained')
for i,name in enumerate(groups):
    mask=np.array([s.split('/')[-1].lower().startswith(name.lower() if name in ('HERMES','COMPASS') else 'dy.'+name.lower()) for s in ids]);covered+=mask
    a,b,c,d,e=np.quantile(r[mask],[0,.25,.5,.75,1]); print(name,mask.sum(),a,e)
    ax.plot([a,e],[i,i],color='#8798a4',lw=1);ax.plot([b,d],[i,i],color=blue,lw=3.4)
    ax.scatter(c,i,s=15,color=orange,zorder=3)
    ax.text(.98,i,str(mask.sum()),ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=7)
np.testing.assert_array_equal(covered,1)
ax.axvline(0,color='.4',ls=':',lw=.8);ax.set_yticks(range(len(groups)),groups);ax.invert_yaxis()
ax.set_xlim(min(r)-.4,max(r)+1.8);ax.set_xlabel(r'$(y-T)/\sqrt{C_{ii}}$')
export(fig,[ax],'residuals')

# Use the exact provenance IDs from the likelihood and check the measurement value.
import hashlib
source=dest.parents[3]/'run-output/historical-closure-baseline-20260915/pv17-row-manifest.jsonl'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='3b40402fc42e3a7c85a0c3842e97cce3dbdbbb872de7478649dbe8c60e4a83c4'
by_id={r['source_id']:r for r in map(json.loads,source.open())}
preds=np.stack([np.load(t['point'])['prediction'] for t in info['selection'].values()])
spectra=[[],[]]
for n,uid in enumerate(ids):
    row=by_id[uid];raw=row['raw']
    hermes=(row['source_path'].endswith('hermes.proton.zxpt-3D.vmsub.mults_piplus.list')
            and .25<raw['x']<.26 and .65<raw['z']<.72)
    e288=(row['experiment']=='E288_400' and raw['Q_GeV']==5.5)
    if hermes or e288:
        np.testing.assert_allclose(raw['value'],y[n],rtol=1e-8,atol=0)
        which=int(e288); factor=1.e36 if e288 else 1.
        moment=raw['qT_GeV' if e288 else 'PhT_GeV']
        spectra[which].append([moment,factor*y[n],factor*sigma[n],factor*preds[:,n].mean(),
                               factor*preds[:,n].min(),factor*preds[:,n].max()])
fig,axes=plt.subplots(1,2,figsize=(6.95,2.55),layout='constrained')
for i,(ax,spec) in enumerate(zip(axes,spectra)):
    t,obs,err,mean,lo,hi=np.array(sorted(spec)).T
    ax.fill_between(t,lo,hi,color='#adc6d6',label='22-start range')
    ax.plot(t,mean,color=blue,marker='s',markersize=3.2,label='22-start mean')
    ax.errorbar(t,obs,yerr=err,fmt='o',color=orange,capsize=2,ms=4,label='Measured')
    ax.set_title(['HERMES proton, positive pion','E288, 400 GeV beam'][i],fontsize=10)
    ax.set_xlabel([r'$P_{hT}$ [GeV]',r'$q_T$ [GeV]'][i])
    ax.set_ylabel([r'$dM/(dz\,dP_{hT})$ [GeV$^{-1}$]',r'$E\,d^3\sigma/d^3q$ [pb GeV$^{-2}$/nucleon]'][i])
    if i:ax.set_yscale('log')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
export(fig,axes,'spectra')

# Generate the four table rows from the same arrays as the machine-readable curves.
tab=[]
for i,q in enumerate(('2.29','3.04')):
    for j,fl in enumerate(('u','d')):
        lo,hi=np.quantile(ff[:,i,j,0],[.16,.84])
        tab.append(f'{q} & '+fl+' & '+f'{fc[i,j,0]:.2g} & {ffsd[i,j,0]:.2g} & [{lo:.2g}, {hi:.2g}]'+chr(92)*2)
(dest/'pion-rows.tex').write_text(chr(10).join(tab)+chr(10))

write('pion-member-peaks.csv',['member','Q_GeV','z','u_zD','d_zD'],
      ([m,sl['Q'],[.334425,.336851][i],*ff[m-1,i,:,0]] for m in all_pion for i,sl in enumerate(info['slices'])))
