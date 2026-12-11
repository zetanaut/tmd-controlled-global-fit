"""Profile fixed simultaneous u/d/s widths from each independent authenticated lineage."""
import argparse
from pathlib import Path
import subprocess
import sys

import torch

from ds_fit import FlavorProfile
from ds_width import REF,launch,read,record,save,sha
from guard_fit import run
from reference import TABLE_SHA
from uds_width import DAY,FROZEN,WIDTHS,JointBoundary,WholeGuard,joint_model,origin,packet


class JointProfile(FlavorProfile):
    def __init__(self,seed,choice,previous=None):
        super().__init__(seed,'uds',1.,previous)
        self.tag=seed+'-uds'
        self.choice=choice
        if previous is None:
            self.warm_raw=Path(choice['point'])
            assert sha(self.warm_raw)==choice['sha256']
            self.start=origin(seed,choice['origin'])[0]
            assert sha(self.start)==choice['original_sha256']
        else:
            self.warm_raw=previous/self.tag/'endpoint.npz'
            self.start=self.warm_raw

    @property
    def source(self):
        return self.choice if self.parent_dir is None else super().source

    def boundary(self,plain):
        return JointBoundary(plain)

    def physical_model(self,theta):
        return joint_model(theta)

    def reached_shape(self,shapes):
        return all(0<curve[0]<=2*REF[f] for f,curve in zip(shapes['flavors'],shapes['xf'],strict=True))

    def record_rows(self,state):
        ids=[28,29,156]
        return dict(kaon_active=state['raw'][ids].tolist(),kaon_fine=state['fine_sidis'][ids].tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--seeds',nargs='+',choices=['MC1','MC2'],default=['MC1','MC2'])
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--worker',action='store_true')
    a=parser.parse_args()
    assert len(set(a.seeds))==len(a.seeds) and min(a.steps,a.rounds)>0
    choices=read(FROZEN/'result.json')
    cases=[JointProfile(seed,choices[seed],a.previous) for seed in a.seeds]
    out=DAY/a.name
    if not a.worker:
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        limits=dict(total_wall=14400,stage_wall=14400,total_CPU=60000,stage_CPU=60000,RSS_bytes=88*1024**3,event_bytes=768*1024**2)
        return launch(out,'combined-fit',limits,widths=WIDTHS,reference=TABLE_SHA,
                      frozen=sha(FROZEN/'result.json'),steps=a.steps,rounds=a.rounds,
                      warm={c.seed:sha(c.warm_raw) for c in cases})
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out.mkdir();(out/'selected').mkdir()
    bank=WholeGuard(packet());cache={};results={}
    for i in range(a.rounds):
        if not cases:break
        folder=out if i==0 else out/f'round{i+1:02}'
        if i:folder.mkdir()
        pending=[]
        for c in cases:
            cell=folder/c.tag
            record(out,'start',seed=c.seed,round=i+1,source=str(c.start),warm=sha(c.warm_raw))
            run(cell,c.start,a.steps,.25,c,verified_bank=bank,operator_cache=cache,profile=c)
            result=read(cell/'result.json')
            qualified='endpoint' in result
            reached=qualified and result['scores']['active']['joint']<=c.stop_score and c.reached_shape(result['tmd'])
            keep=dict(qualified=qualified,reached=reached,cell=str(cell),endpoint=result.get('endpoint'))
            results[c.seed]=keep
            if reached or not qualified or i+1==a.rounds:
                save(out/'selected'/(c.seed+'.json'),keep)
            else:pending.append(JointProfile(c.seed,c.choice,folder))
        cases=pending
    save(out/'result.json',results)


if __name__=='__main__':
    sys.exit(main())
