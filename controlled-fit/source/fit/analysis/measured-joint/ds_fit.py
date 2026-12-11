"""Profile the first common reference-scale d and s rate on both measured starts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from ds_width import (DAY,FROZEN,GRID,PARENTS,REF,ROWS,FlavorBoundary,WholeGuard,
                      launch,model,packet,parent,read,record,save,sha)
from incoming_profile import Profile
from ds_correction import corrected_trial
from ds_qp import projected_step
from fit import MU
from ds_d0_rms import RMSControls
from guard_fit import run
from reference import TABLE_SHA


def choose(scan):
    selected = {}
    for flavor,idx in [('d',0),('s',2)]:
        for rate in GRID:
            cells=[scan[f'{seed}-{flavor}-{rate:g}'] for seed in PARENTS]
            if all(0 < c['tmd']['xf'][idx][0] <= 2*REF[flavor] for c in cells):
                selected[flavor]=rate
                break
        if flavor not in selected:
            raise ValueError(f'{flavor} reference-scale peak outside scan')
    return selected


class FlavorProfile(Profile):
    def __init__(self,seed,flavor,rate,continuation=None):
        super().__init__(seed,rate,flavor,parent_dir=continuation,stop_score=1.445)
        if continuation is None:
            self.warm_raw=FROZEN/(self.tag+'.npz')

    @property
    def source(self):
        if self.parent_dir is not None:
            return super().source
        return read(FROZEN/(self.tag+'.json'))

    def boundary(self,plain):
        return FlavorBoundary(plain,self.scope,self.strength)

    def physical_model(self,theta):
        return model(theta,self.scope,self.strength)

    def reached_shape(self,shapes):
        j=shapes['flavors'].index(self.scope)
        return (0 < shapes['xf'][1][0] <= 2*REF['u'] and
                0 < shapes['xf'][j][0] <= 2*REF[self.scope])

    full_fixed=True

    def verify_additional_controls(self,checkpoint,state,pack):
        state['fixed_layout'].verify(state['fixed_differences'],checkpoint)
        self.collider.verify(checkpoint,state['margin'])

    extra_controls=RMSControls
    refresh_interval=1

    def fit_direction(self,v,radius,out,i):
        bar=v.get('bar')
        # Exact Jacobian carries the barrier derivative; the following secant step
        # uses the most recent exact value until the next refresh.
        if bar is not None:self.barrier=bar
        step,active,info=projected_step(v['J'],v['resid'],v['A'],v['margin'],radius,
                                        barrier=self.barrier,mu=MU)
        record(out,'projected-step',iteration=i+1,radius=radius,**info)
        return step,active

    def trial(self,state,x,v,step,out):
        return corrected_trial(state,x,v,step,out,record)

    def record_rows(self,state):
        return dict(kaon_active=state['raw'][ROWS].tolist(),
                    kaon_fine=state['fine_sidis'][ROWS].tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--rounds',type=int,default=1)
    parser.add_argument('--cells',default='MC1:d,MC2:d,MC1:s,MC2:s')
    parser.add_argument('--continuation',type=Path)
    parser.add_argument('--resume-from',action='append',default=[],metavar='CELL=RUN',
                        help='override the source run for one admitted case')
    parser.add_argument('--fresh-cells',default='',help='cells using frozen parents in a mixed restart')
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    out=DAY/args.name
    frozen_result=FROZEN/'result.json'
    choices=choose(read(frozen_result))
    names=args.cells.split(',')
    fresh=set(filter(None,args.fresh_cells.split(',')))
    if not fresh.issubset(names) or (fresh and args.continuation is None):
        raise ValueError('mixed cells must be explicitly included in a continuation')
    overrides=dict(v.split('=',1) for v in args.resume_from)
    if not set(overrides).issubset(set(names)-fresh):
        raise ValueError('resume overrides must name included admitted cells')
    cases=[]
    for name in names:
        seed,flavor=name.split(':')
        continuation=Path(overrides[name]) if name in overrides else args.continuation
        cases.append(FlavorProfile(seed,flavor,choices[flavor],None if name in fresh else continuation))
    if not args.worker:
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        limits=dict(total_wall=14400,stage_wall=14400,total_CPU=60000,stage_CPU=60000,
                    RSS_bytes=88*1024**3,event_bytes=768*1024**2)
        return launch(out,'conditional-fit',limits,choices=choices,cells=[c.tag for c in cases],
                      reference=TABLE_SHA,steps=args.steps,rounds=args.rounds,fresh=sorted(fresh),resume_from=overrides,frozen_result=sha(frozen_result),
                      warm={c.tag:sha(c.warm_raw) for c in cases})
    out.mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bank=WholeGuard(packet())
    operators={}
    if not (args.steps>=1 and args.rounds>=1):
        raise ValueError('positive number of rounds and profile updates required')
    final=out/'selected'
    final.mkdir()
    results={}
    for ix in range(1,args.rounds+1):
        if not cases:
            break
        folder=out if ix==1 else out/f'round{ix:02}'
        if ix>1:folder.mkdir()
        pending=[]
        for case in cases:
            cell=folder/case.tag
            record(out,'start',cell=case.tag,round=ix,warm=sha(case.warm_raw))
            start=case.warm_raw if case.parent_dir is not None else parent(case.seed)
            run(cell,start,args.steps,.25,case,verified_bank=bank,operator_cache=operators,profile=case)
            result=read(cell/'result.json')
            results[case.tag]=result
            qualified='endpoint' in result
            reached=qualified and result['scores']['active']['joint']<=case.stop_score and case.reached_shape(result['tmd'])
            if reached or not qualified or ix==args.rounds:
                save(final/(case.tag+'.json'),dict(cell=str(cell),qualified=qualified,
                     reached=reached,round=ix,endpoint=result.get('endpoint')))
            else:
                pending.append(FlavorProfile(case.seed,case.scope,case.strength,folder))
        cases=pending
    save(out/'result.json',results)


if __name__=='__main__':
    sys.exit(main())
