"""Locate limiting numerical rows for guarded flavor profile updates."""
import argparse
import sys

import numpy as np
import torch
from ds_width import DAY,Data,WholeGuard,launch,model,packet,record,save,sha


def inspect(out,path):
    out.mkdir()
    torch.set_num_threads(1)
    with np.load(path) as z:theta=z['theta']
    seed,flavor,rate=path.parent.name.split('-')
    pack=packet()
    bank=WholeGuard(pack)
    roles=bank.raw_rules(model(theta,flavor,float(rate)))
    with np.load(path) as z:
        np.testing.assert_allclose((roles['active']-z['raw'])*pack['raw_error_scale'],0,atol=1e-7)
    assert bank.verdict(roles)['admitted']
    data=Data(pack)
    m=data.m
    pairs={k:(k,'fine') for k in roles if k!='fine'}
    pairs.update(pack['comparison_pairs'])
    reports={}
    for name,(a,b) in pairs.items():
        # Ordinary collider and fixed-target DY rows have direct observable units.
        ix=np.arange(535,820)
        err=(abs(roles[a][ix]-roles[b][ix])+np.array(pack['DY_fixed_error_raw'])[:len(ix)])/m.raw_sigma[ix]
        high=np.argsort(-err)[:5]
        reports[name]=[dict(raw=int(ix[i]),id=m.raw_ids[ix[i]],envelope=float(err[i])) for i in high]
    save(out/'result.json',dict(source=str(path),sha=sha(path),rows=reports))
    record(out,'complete',checks=len(reports))


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('point',type=Path)
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    out=DAY/a.name
    if a.worker:inspect(out,a.point)
    else:
        lim=dict(total_wall=900,stage_wall=900,total_CPU=3600,stage_CPU=3600,
                 RSS_bytes=72*1024**3,event_bytes=64*1024**2)
        sys.exit(launch(out,'saved-point-row-controls',lim,checkpoint=sha(a.point)))
