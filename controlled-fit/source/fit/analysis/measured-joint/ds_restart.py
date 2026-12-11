"""Rehydrate and check complete whole-rule vectors for an interrupted conditional cell."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

from ds_width import (DAY,Data,WholeGuard,inputs,launch,model,packet,read,record,save,sha,tmd)


def restore(out,sources):
    out.mkdir()
    torch.set_num_threads(1)
    pack=packet()
    bank=WholeGuard(pack)
    data=Data(pack)
    cache,rules=inputs()
    result={}
    for path in sources:
        tag=path.parent.name
        seed,f,rate=tag.split('-')
        events=[json.loads(l) for l in (path.parent/'events.jsonl').read_text().splitlines()]
        accepted=[v for v in events if v['event']=='qualified' and v['sha256']==sha(path)]
        entry,=accepted
        assert entry['whole']['admitted']
        cell=out/tag
        cell.mkdir()
        with np.load(path) as z:
            theta,expected=z['theta'],z['raw']
        net=model(theta,f,float(rate))
        raws=bank.raw_rules(net)
        np.testing.assert_allclose((raws['active']-expected)*pack['raw_error_scale'],0,atol=1e-7)
        verdict=bank.verdict(raws)
        assert verdict['admitted']
        scores={}
        for k in ('active','fine'):
            pred,_,r=data.model(raws[k])
            scores[k]=data.summarize(pred,r)
        np.testing.assert_allclose(entry['joint'],scores['active']['joint'],atol=1e-9)
        endpoint=cell/'endpoint.npz'
        np.savez_compressed(endpoint,theta=theta,raw=raws['active'],prediction=data.model(raws['active'])[0],
                            **{'role_'+k:v for k,v in raws.items()})
        z=dict(source=tag,checkpoint_sha256=sha(path),index=entry['index'],scores=scores,tmd=tmd(net,cache,rules),
               verdict=verdict,endpoint=sha(endpoint))
        save(cell/'result.json',z)
        result[tag]=z
        record(out,'restored',cell=tag,index=entry['index'],joint=scores['active']['joint'])
    save(out/'result.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('points',type=Path,nargs='+')
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    out=DAY/a.name
    if a.worker:restore(out,a.points)
    else:
        limits=dict(total_wall=1200,stage_wall=1200,total_CPU=4800,stage_CPU=4800,
                    RSS_bytes=72*1024**3,event_bytes=64*1024**2)
        sys.exit(launch(out,'verified-state-reconstruction',limits,checkpoints={str(p):sha(p) for p in a.points}))
