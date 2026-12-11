"""Independently replay a newly accepted whole-guard smoke endpoint on CPU."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from paired_review import ROOT,STAGE,catalog_hash,local_supervisor,matrix,save,sha


def main():
    p=argparse.ArgumentParser()
    p.add_argument('seed',choices=('MC1','MC2'))
    p.add_argument('--source-attempt',default='a01')
    p.add_argument('--attempt',default='a01')
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    day=STAGE/'20261129'
    source=day/f'whole-guard-smoke-{a.seed}-{a.source_attempt}'
    assert json.loads(source.with_suffix('.supervisor.json').read_text())['exit_code']==0
    result=json.loads((source/'result.json').read_text())['result']
    point=source/'step/endpoint.npz'
    identity=json.loads((source/'step/identity.json').read_text())
    assert identity['seed']==a.seed and identity['length']==16 and identity['reference_weight']==0
    assert result['accepted']==1 and sha(point)==result['endpoint']
    out=day/f'whole-guard-oracle-{a.seed}-{a.attempt}'
    if a.worker:
        with np.load(point) as z:
            matrix(out,{'endpoint':(z['theta'],16,z['raw'])})
        verdict=json.loads((out/'result.json').read_text())['endpoint']
        assert verdict['admitted'] and abs(verdict['scores']['active']['joint']-result['joint'])<1e-8
        return 0
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
    limits=dict(total_wall=1800,stage_wall=1800,total_CPU=1800,stage_CPU=1800,RSS_bytes=30*1024**3,event_bytes=768*1024**2)
    spec=dict(owner='local-whole-guard-independent-review-20261129',start=time.time(),deadline=time.time()+1800,limits=limits,
              source=str(point),sha256=sha(point),output=str(out),catalog=catalog_hash,seed=a.seed,
              revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(out.name+'.json')
    save(claim,spec)
    assert json.loads(claim.read_text())==spec
    return local_supervisor.supervise(out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits)


if __name__=='__main__':
    sys.exit(main())
