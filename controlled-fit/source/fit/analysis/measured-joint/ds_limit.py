"""Identify signed raw and mapped constraints approached on a saved same-seed direction."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from ds_width import DAY,Data,WholeGuard,launch,model,packet,save,sha
from tmdlab.o02_assembly import transform


def margins(p,bank,raws):
    mapping=p['mapping']
    metric=p['metric']
    d0=p['d0']
    pairs=[(k,'fine') for k in raws if k!='fine']+list(p['comparison_pairs'].values())
    mapped={k:transform(v,mapping,d0,require_positive=False)[0] for k,v in raws.items()}
    fixed=np.r_[np.zeros(535),p['DY_fixed_error_raw'],p['D0_fixed_error_pb']]
    rows=[]
    for a,b in pairs:
        scale=1/mapping.raw_sigma.copy()
        scale[mapping.d0_raw_indices]=d0.profile(raws[b][mapping.d0_raw_indices],row_ids=d0.row_ids).amplitude_per_pb/d0.widths_GeV/d0.sigma
        raw=(abs(raws[a]-raws[b])+fixed)*scale
        scored=abs(mapped[a]-mapped[b])/metric.sigma
        for space,errs,indices in [('raw',raw,np.arange(len(raw))),('scored',scored,mapping.scored_raw_indices)]:
            for proc in ('SIDIS','DY','D0'):
                mask=bank.process[indices]==proc
                i=int(np.argmax(np.where(mask,errs,-np.inf)))
                rows.append(dict(a=a,b=b,space=space,process=proc,raw=int(indices[i]),
                               id=mapping.raw_ids[indices[i]],maximum=float(errs[i]),rms=float(np.sqrt(np.mean(errs[mask]**2)))))
    return sorted(rows,key=lambda r:-r['maximum'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('left',type=Path)
    ap.add_argument('right',type=Path)
    ap.add_argument('--worker',action='store_true')
    args=ap.parse_args()
    out=DAY/args.name
    if not args.worker:
        lim=dict(total_wall=1200,stage_wall=1200,total_CPU=7200,stage_CPU=7200,RSS_bytes=72*1024**3,event_bytes=64*1024**2)
        return launch(out,'saved-direction-boundary',lim,source=[sha(v) for v in (args.left,args.right)])
    assert args.left.parent==args.right.parent
    seed,flavor,rate=args.left.parent.name.split('-')
    out.mkdir()
    torch.set_num_threads(1)
    p=packet();bank=WholeGuard(p)
    with np.load(args.left) as z:left=z['theta']
    with np.load(args.right) as z:right=z['theta'];saved=z['raw']
    results=[]
    for factor in (0.,2.,16.):
        roles=bank.raw_rules(model(right+factor*(right-left),flavor,float(rate)))
        verdict=bank.verdict(roles)
        if factor==0.:
            assert verdict['admitted']
            assert np.max(np.abs((roles['active']-saved)*p['raw_error_scale']))<1e-7
        rows=margins(p,bank,roles)
        results.append(dict(factor=factor,verdict=verdict,rows=rows))
    save(out/'result.json',dict(source=[str(args.left),str(args.right)],results=results))


if __name__=='__main__':
    sys.exit(main())
