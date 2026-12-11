"""SIDIS ratios and absolute point predictions from saved conditional fits."""
import os
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[3]
STAGE = (Path(os.environ['TMD_ARCHIVE']) / 'staging')
DAY = STAGE/'20261201'
ALPHA = 1 / 137.035999084
GEV_MINUS2_TO_NB = 389379.37


def checked_bytes(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected input hash for {path}')
    return data


def main():
    manifest = checked_bytes(ROOT/'run-output/historical-closure-baseline-20260915/pv17-row-manifest.jsonl',
                             '3b40402fc42e3a7c85a0c3842e97cce3dbdbbb872de7478649dbe8c60e4a83c4')
    rows = {r['source_id']:r for r in map(json.loads,manifest.splitlines())}
    source = json.loads(checked_bytes(ROOT/'run-output/m03o-w-campaign-20261009-attempt01/input-spec.json',
                                        'dba2917b7139a52a3b59765b37d26ef9189148354c121bceca578433d73735f5'))
    cached = json.loads(checked_bytes(source['normalization_cache_path'], source['normalization_cache_sha256']))
    norm = {r['source_id']:r for r in cached['records']}
    with np.load(DAY/'uds-exp-replica-paired-dec03-a01/draw-000.npz') as f:
        ids=f['row_ids']; data=f['data']
    with np.load(DAY/'uds-exp-quick-obs-dec03-a01/MC10.npz') as f:
        sigma=f['sigma']
    ix=[i for i,key in enumerate(ids) if rows[key]['experiment'] in ('HERMES','COMPASS')]
    scored=[ids[i] for i in ix]
    reference={key:rows[key]['normalization'].get('denominator_source_id') for key in scored}
    keys=set(scored) | {k for k in reference.values() if k is not None}
    raw_index={k:i for i,k in enumerate(sorted(keys,key=lambda k:rows[k]['selected_index']))}
    assert len(scored)==471 and len(raw_index)==535
    selection=json.loads((STAGE/'20261204/uds-published-compare-a01/result.json').read_text())['selection']
    mult, fitted=[], []
    for row in selection.values():
        checked_bytes(row['point'],row['sha256'])
        with np.load(row['point']) as z:
            raw=z['raw']; pred=z['prediction'][ix]
            m=np.array([raw[raw_index[k]] for k in scored])
            d=np.array([raw[raw_index[reference[k]]] if reference[k] else 1 for k in scored])
            np.testing.assert_allclose(m/d,pred,rtol=1e-12,atol=0)
            mult.append(m); fitted.append(pred)
    assert len(mult)==22
    mult=np.asarray(mult); fitted=np.asarray(fitted)
    panels=[[] for _ in range(3)]
    table=[]
    for i,(n,key) in enumerate(zip(ix,scored,strict=True)):
        row=rows[key]; src=row['raw']; fixed=norm[key]; q=fixed['query']; f2,fl=fixed['DIS']
        x,z,Q,y,p=(q[k] for k in ('x','z','Q','y','PhT'))
        np.testing.assert_allclose([x,z,Q**2,p],[src['x'],src['z'],src['Q2_GeV2'],src['PhT_GeV']],rtol=1e-14)
        dis = GEV_MINUS2_TO_NB * 2*np.pi*ALPHA**2*((1+(1-y)**2)*f2-y*y*fl)/(x*Q**4)
        assert dis>0 and np.isfinite(dis)
        cross = dis*mult[:,i]
        measured = src['value']/(rows[reference[key]]['raw']['value'] if reference[key] else 1)
        np.testing.assert_allclose(measured,data[n],rtol=1e-10,atol=0)
        def triple(values):
            return [values.mean(),values.min(),values.max()]
        table.append([key,row['experiment'],x,Q**2,y,z,p,dis,*triple(fitted[:,i]),*triple(mult[:,i]),*triple(cross)])
        group=row['normalization'].get('group','') or ''
        path=row['source_path']
        if 'hermes.proton.' in path and .25<x<.26 and .65<z<.72:
            col=0 if 'mults_pi' in path else 1
        elif group in ('COMPASS_piplus_spectrum_112','COMPASS_piminus_spectrum_112'):
            col=2
        else:continue
        panels[col].append(('+' if 'plus' in path else '-',p,data[n],sigma[n],*triple(fitted[:,i]),*triple(cross)))
    assert [len(v) for v in panels]==[8,8,22]
    with (DEST/'sidis-fitted-curves.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['source_id','experiment','x','Q2_GeV2','y','z','PhT_GeV','inclusive_nb_per_GeV2',
                    *[f'{k}_{s}' for k in ('scored','M_per_GeV','cross_nb_per_GeV3') for s in ('mean','min','max')]])
        w.writerows(table)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,sharex='col',figsize=(7.2,4.0),layout='constrained')
    for j,series in enumerate(panels):
        top,bottom=axes[:,j]
        for charge,color,marker,style in [('+','#17567a','o','-'),('-','#b7521b','s','--')]:
            points=sorted((row[1:] for row in series if row[0]==charge))
            p,y,e,m,lo,hi,c,a,b=np.array(points).T
            top.errorbar(p,y,yerr=e,fmt=marker,ms=3,lw=.7,capsize=1.5,color=color)
            for ax,mean,lower,upper in ((top,m,lo,hi),(bottom,c,a,b)):
                ax.fill_between(p,lower,upper,color=color,alpha=.24,lw=0)
                ax.plot(p,mean,style,color=color,lw=1.3,label='positive' if charge=='+' else 'negative')
                ax.set_ylim(bottom=0)
        top.set_title(['HERMES proton, $\\pi^\\pm$','HERMES proton, $K^\\pm$','COMPASS deuteron, $h^\\pm$'][j])
        top.set_ylabel(r'$M_i/M_0$' if j==2 else r'$M$ [GeV$^{-1}$]')
        bottom.set_xlabel(r'$P_{hT}$ [GeV]');bottom.set_ylabel(r'$S_h$ [nb GeV$^{-3}$]')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    fig.savefig(DEST/'sidis-absolute.pdf',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

if __name__=='__main__':
    main()
