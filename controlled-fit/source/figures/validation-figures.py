"""Rebuild the DY inventory, proton surfaces and finite-library recovery display."""
import os
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from scipy.interpolate import PchipInterpolator

dest = Path(__file__).resolve().parent
stage = (Path(os.environ['TMD_ARCHIVE']) / 'staging')
current = stage/'20261207'
starts = stage/'20261204/uds-published-compare-a01'
day = stage/'20261201'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})
blue, orange = '#17567a', '#b7521b'

def finish(fig, name):
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

def save_rows(name, headers, values):
    with (dest/name).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(headers)
        w.writerows(values)

def verified(directory):
    assert json.loads(directory.with_suffix('.supervisor.json').read_text())['exit_code']==0

def spectra():
    source=dest.parents[3]/'run-output/historical-closure-baseline-20260915/pv17-row-manifest.jsonl'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='3b40402fc42e3a7c85a0c3842e97cce3dbdbbb872de7478649dbe8c60e4a83c4'
    by_id={row['source_id']:row for row in map(json.loads,source.open())}
    selection=json.loads((starts/'result.json').read_text())['selection']
    predictions=[]
    for row in selection.values():
        file=Path(row['point'])
        assert hashlib.sha256(file.read_bytes()).hexdigest()==row['sha256']
        with np.load(file) as f: predictions.append(f['prediction'])
    predictions=np.stack(predictions)
    with np.load(day/'uds-exp-replica-paired-dec03-a01/draw-000.npz') as f:
        ids=f['row_ids'];data=f['data']
    with np.load(day/'uds-exp-quick-obs-dec03-a01/MC10.npz') as f:
        errors=f['sigma']
    series={}
    for i,uid in enumerate(ids):
        row=by_id[uid]
        if row['experiment'] in ('COMPASS','HERMES'): continue
        raw=row['raw']
        np.testing.assert_allclose(raw['value'],data[i],atol=0,rtol=1e-8)
        scale=1e36 if row['experiment'].startswith(('E288','E605')) else 1
        series.setdefault(row['experiment'],[]).append([raw['Q_GeV'],raw['qT_GeV'],data[i]*scale,
            errors[i]*scale,predictions[:,i].mean()*scale,predictions[:,i].min()*scale,
            predictions[:,i].max()*scale])
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.8),layout='constrained')
    for panel,ax in enumerate(axes):
        for charge,color,marker in [('plus',blue,'o'),('minus',orange,'s')]:
            points=[]
            for n,uid in enumerate(ids):
                row=by_id[uid];raw=row['raw']
                if panel==0:
                    use=('hermes.proton.' in row['source_path'] and row['source_path'].endswith('k'+charge+'.list')
                         and .25<raw['x']<.26 and .65<raw['z']<.72)
                else:use=row['normalization'].get('group')=='COMPASS_pi'+charge+'_spectrum_112'
                if use:
                    expected=row['raw']['value'] if panel==0 else row['transformed']['value']
                    np.testing.assert_allclose(data[n],expected,rtol=1e-7)
                    points.append([raw['PhT_GeV'],data[n],errors[n],predictions[:,n].mean(),predictions[:,n].min(),predictions[:,n].max()])
            assert len(points)==(4 if panel==0 else 11)
            t,y,e,mn,lo,hi=np.array(sorted(points)).T
            ax.fill_between(t,lo,hi,color=color,alpha=.2)
            name=('K' if panel==0 else 'h')+('+' if charge=='plus' else '−')
            ax.plot(t,mn,color=color,lw=1.4,label=name+' fit')
            ax.errorbar(t,y,yerr=e,fmt=marker,ms=3,lw=.7,capsize=1.2,color=color,label=name+' data')
        ax.set_xlabel(r'$P_{hT}$ [GeV]');ax.legend(frameon=False,ncol=2,fontsize=7)
    axes[0].set_title('HERMES proton, charged kaons');axes[0].set_ylabel(r'$dM/(dz\,dP_{hT})$ [GeV$^{-1}$]')
    axes[1].set_title('COMPASS deuteron, charged hadrons');axes[1].set_ylabel(r'$M_i/M_0$')
    finish(fig,'sidis-charged')
    assert sum(map(len,series.values()))==293
    fig,axes=plt.subplots(2,2,figsize=(7.15,4.9),layout='constrained')
    for ax,name in zip(axes.flat,('E288_200','E288_300','E288_400','E605')):
        rows=np.array(series[name])
        masses=np.unique(rows[:,0])
        colors=plt.cm.viridis(np.linspace(.04,.82,len(masses)))
        for mass,color in zip(masses,colors):
            q,t,y,e,mean,lo,hi=rows[rows[:,0]==mass].T
            order=np.argsort(t)
            ax.fill_between(t[order],lo[order],hi[order],color=color,alpha=.23,lw=0)
            ax.plot(t[order],mean[order],color=color,lw=1.1,label=f'{mass:g}')
            ax.errorbar(t,y,yerr=e,fmt='.',ms=3,color=color,lw=.5,capsize=.6)
        ax.set_title(name.replace('E288_','E288, ') + (' GeV beam' if 'E288' in name else ''))
        ax.set_yscale('log');ax.legend(title='$Q$ [GeV]',fontsize=6.5,title_fontsize=7,ncol=2,frameon=False)
    fig.supxlabel(r'$q_T$ [GeV]',fontsize=10)
    fig.supylabel(r'$E\,d^3\sigma/d^3q$ [pb GeV$^{-2}$/nucleon]',fontsize=10)
    finish(fig,'dy-fixed-target')
    fig,axes=plt.subplots(2,2,figsize=(7.15,4.6),layout='constrained')
    for ax,name in zip(axes.flat,('CDF_RunI','CDF_RunII','D0_RunI','D0_RunII')):
        rows=np.array(sorted(series[name],key=lambda r:r[1]))
        _,t,y,e,mean,lo,hi=rows.T
        ax.fill_between(t,lo,hi,color=blue,alpha=.24,label='22-start range')
        ax.plot(t,mean,color=blue,lw=1.3,label='22-start mean')
        ax.errorbar(t,y,yerr=e,fmt='o',ms=2.7,lw=.65,capsize=1,color=orange,label='Data')
        ax.set_title(name.replace('_Run',' Run ').replace('D0',r'D$\O$'))
        ax.set_ylabel(r'$(1/\sigma)\,d\sigma/dq_T$ [GeV$^{-1}$]' if name=='D0_RunII' else r'$d\sigma/dq_T$ [pb/GeV]')
        ax.set_ylim(bottom=0)
    fig.supxlabel(r'$q_T$ [GeV]',fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',frameon=False,ncol=3)
    finish(fig,'dy-collider')
    save_rows('dy-fitted-curves.csv',['experiment','Q_GeV','qT_GeV','fit_mean','fit_min','fit_max'],
              ([exp,*row[:2],*row[4:]] for exp,rows in series.items() for row in rows))

def surfaces():
    d=current/'prd-proton-surface-a01';verified(d)
    with np.load(d/'surface.npz') as f:
        x,k,Q=f['x'],f['k'],float(f['Q']); a=f['curves']
    assert a.shape==(22,len(x),2,len(k)) and np.all(np.diff(x)>0) and np.all(np.diff(k)>0)
    avg,sd=a.mean(0),a.std(0,ddof=1)
    lo,median,hi=np.quantile(a,[.16,.50,.84],axis=0)
    floor=1e-8  # GeV^-2
    width=50*(hi-lo)/np.maximum(abs(median),floor)
    assert np.isfinite(width).all()
    slice_floor=.05*np.max(abs(median),axis=-1,keepdims=True)
    color_width=50*(hi-lo)/np.maximum(np.abs(median),slice_floor)
    save_rows('proton-surfaces.csv',['x','Q_GeV','kT_GeV','flavor','mean','sd','p16','p84','median',
                                    'relative_halfwidth_percent','dy_color_halfwidth_percent'],
              ([v,Q,t,f,avg[i,j,h],sd[i,j,h],lo[i,j,h],hi[i,j,h],median[i,j,h],width[i,j,h],color_width[i,j,h]]
               for i,v in enumerate(x) for j,f in enumerate(('u','d')) for h,t in enumerate(k)))

    # Adapt render_prd_figures_full96.py to the evaluated joint-fit grids.
    lx=np.log10(x)
    ridge_rows=np.array([0,5,18,31])
    ridge_half_width=.0035*np.ptp(lx)
    ridge_edges=np.clip(lx[ridge_rows,None]+np.array([-1,1])*ridge_half_width,lx[0],lx[-1])
    display_x=np.unique(np.r_[lx,np.linspace(lx[0],lx[-1],90),ridge_edges.ravel()])
    display_k=np.union1d(k,np.linspace(k[0],k[-1],181))
    K,LX=np.meshgrid(display_k,display_x)
    cmap=plt.get_cmap('magma')
    norm=colors.Normalize(0,200,clip=True)
    with plt.rc_context({'font.family':'serif','mathtext.fontset':'cm','font.size':13,
                         'savefig.dpi':360,'pdf.fonttype':42}):
        fig=plt.figure(figsize=(13.8,5.05))
        for j,flavor in enumerate(('u','d')):
            quantiles=np.stack((lo[:,j],median[:,j],hi[:,j]))
            rendered=PchipInterpolator(lx,quantiles,axis=1)(display_x)
            low,mid,high=PchipInterpolator(k,rendered,axis=2)(display_k)
            np.testing.assert_allclose(mid[np.ix_(np.searchsorted(display_x,lx),np.searchsorted(display_k,k))],
                                       median[:,j],rtol=1e-12,atol=1e-13)
            low=np.minimum(low,mid)
            high=np.maximum(high,mid)
            rel=50*(high-low)/np.maximum(np.abs(mid),.05*np.max(abs(mid),axis=1,keepdims=True))
            face=cmap(norm(rel))
            # Embed the traces in the mesh so the near surface hides the far side.
            row_centers=(display_x[:-1]+display_x[1:])/2
            ridge=np.min(abs(row_centers[:,None]-lx[ridge_rows]),axis=1)<ridge_half_width
            face[np.flatnonzero(ridge),:,:3]=(.64,.64,.64)
            ax=fig.add_axes([.01+j*.462,.10,.398,.82],projection='3d',computed_zorder=False)
            ax.plot_surface(K,LX,mid,facecolors=face,linewidth=0,antialiased=False,shade=False,
                            rcount=len(display_x),ccount=len(display_k),rasterized=True)
            span=np.ptp(mid)
            ax.set(xlim=(k[0],k[-1]),ylim=(lx[-1],lx[0]),zlim=(min(0.,mid.min())-.03*span,mid.max()+.08*span))
            ax.set_xlabel(r'$k_T$ [GeV]',labelpad=6)
            ax.set_ylabel(r'$x$',labelpad=8)
            ax.set_zlabel(rf'$x f_1^{{{flavor}}}(x,k_T;Q)$ [GeV$^{{-2}}$]',labelpad=2,fontsize=12)
            ax.set_yticks(lx[ridge_rows],labels=[f'{x[row]:.3f}' for row in ridge_rows])
            ax.set_xticks(np.arange(0,3.1,.5))
            ax.tick_params(labelsize=10,pad=2)
            for label in ax.get_yticklabels():
                label.set_horizontalalignment('left')
            ax.get_xticklabels()[-1].set_horizontalalignment('right')
            ax.set_box_aspect((1.35,1,.78))
            ax.view_init(elev=24,azim=-54)
            ax.grid(False)
            for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
                axis.pane.set_facecolor((1,1,1,0))
                axis.pane.set_edgecolor((.7,.7,.7,.75))
            ax.set_title(f'$'+flavor+rf'$, $Q={Q:.2f}$ GeV',fontsize=18,pad=0)
        scale=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.933,.265,.013,.45]),
                           extend='max',ticks=[0,50,100,150,200])
        scale.ax.tick_params(labelsize=11)
        scale.set_label('Start spread, relative 68% half-width [%]',fontsize=12,labelpad=8)
        finish(fig,'proton-surfaces')

def closure():
    d=current/'prd-library-closure-a01';verified(d)
    with np.load(d/'recovery.npz') as z:
        labels,choices,j,gap,peaks=(z[k] for k in ('labels','choices','heldout','gap','peak'))
    err=peaks[j]-peaks
    fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),layout='constrained')
    for col,(ax,fl) in enumerate(zip(axes,('u','d'))):
        ax.axhline(0,color='.4',lw=.7)
        ax.scatter(gap,err[:,col],s=18,color=blue)
        ax.set_xlabel(r'Nearest alternative, $\Delta\chi^2/764$')
        ax.set_ylabel(r'$\Delta[x f_1(0)]$ [GeV$^{-2}$]')
        ax.set_title(f'{fl} quark')
    finish(fig,'closure-held-out')
    save_rows('closure-generators.csv',['generator','nearest_other','delta_chi2_per_point',
              'u_peak_error','d_peak_error','correct_of_32'],
              ([label,labels[j[i]],gap[i],*err[i],int((choices[i]==i).sum())] for i,label in enumerate(labels)))

if __name__=='__main__':
    spectra()
    surfaces()
    closure()
