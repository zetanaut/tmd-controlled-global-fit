"""Whole-pilot CPU admission for pre-likelihood seeds and saved tail-refit checkpoints."""
import os
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from control import Data,ROOT,STAGE,compare,compare_pairs,dy,local_supervisor,packet,record,save,score_raw,sha,sidis
from tail_screen import catalog_hash,model_at,physical_curves

today=STAGE/'20261128'
old=STAGE/'20261127'
inputs={'MC1':((Path(os.environ['TMD_STUDY']) / 'run-output/m07j-MC1-fit-20261112-attempt01/fit-state0.npz'),
    '83e634ad134d1951e9ecbf18814c904bb836a10048e28bc52af9e6d9834576cc','array0'),
        'MC2':(old/'measured-MC2-seed-a01/seed.npz','78b428efe652bae862f3d823a788d9b6119638baebd258f6a8ee3c2c6528037c','theta')}
def source(seed):
    point,pin,key=inputs[seed]
    if sha(point)!=pin:raise ValueError('independent seed hash mismatch')
    with np.load(point) as z:return z[key].copy()
def read(path):
    return json.loads(path.read_text())

@torch.no_grad()
def matrix(out,states):
    out.mkdir();torch.set_num_threads(1)
    pack=packet();data=Data(pack);mapping=data.m
    bank=old/'measured-joint-controls-a01'
    assert sha(bank/'index.json')==catalog_hash
    index=read(bank/'index.json')
    assert index['family']==pack['numerical_family_identity'] and index['raw_ids']==list(mapping.raw_ids)
    for name,h in index['hashes'].items():assert sha(bank/name)==h
    slots=index['slots']
    networks={key:model_at(theta,length) for key,(theta,length,_) in states.items()}
    values={key:np.full(max(max(ix) for ix in slots.values())+1,np.nan) for key in states}
    for g in index['groups']:
        for key,net in networks.items():
            a=bank/g['stem']
            values[key][g['ids']]=sidis(a,net) if g['kind']=='SIDIS' else dy(a,net,len(g['ids']),g['kind']=='D0')
        record(out,'group',stem=g['stem'])
    process=np.array([e['kind'] for e in pack['manifest']['entries']])
    results={}
    for key,(theta,length,rawref) in states.items():
        assert np.isfinite(values[key]).all()
        raws={role:values[key][ix] for role,ix in slots.items()}
        if rawref is not None:
            np.testing.assert_allclose((raws['active']-rawref)*pack['raw_error_scale'],0.,atol=1e-7)
        sp=process[mapping.scored_raw_indices]
        whole=compare(pack,raws['fine'],{k:v for k,v in raws.items() if k!='fine'},process,sp)
        pairs=compare_pairs(pack,raws,pack['comparison_pairs'],process,sp)
        signs=[k for k,v in raws.items() if score_raw(pack,v)['status']!='admissible']
        stats={}
        for role in ('active','fine'):
            prediction,_,r=data.model(raws[role]);stats[role]=data.summarize(prediction,r)
        admissible=whole['numerical_controls_passed'] and pairs['passed'] and whole['fine_admissible'] and not signs
        results[key]=dict(admitted=bool(admissible),whole=whole['numerical_controls_passed'],pairs=pairs['passed'],scores=stats,length=length,
           failed_roles=[k for k,v in whole['controls'].items() if not v['passed']],nonpositive_roles=signs)
        np.savez_compressed(out/(key+'-roles.npz'),**raws)
        np.savez(out/(key+'.npz'),theta=theta,raw=raws['active'],prediction=data.model(raws['active'])[0])
        results[key]['point_sha']=sha(out/(key+'.npz'))
        save(out/(key+'-matrix.json'),dict(whole=whole,pairs=pairs))
    save(out/'result.json',results)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('preflight','matrix','curves'))
    ap.add_argument('seed',choices=inputs);ap.add_argument('out',type=Path)
    ap.add_argument('--length',type=int,choices=(16,64));ap.add_argument('--points',nargs='+',type=Path)
    ap.add_argument('--worker',action='store_true')
    a=ap.parse_args()
    assert a.out.parent==today
    if a.action=='preflight':
        assert not a.length and not a.points
    else:
        assert a.length and a.points and len({p.stem for p in a.points})==len(a.points)
        for point in a.points:
            assert point.parent.parent==today and point.parent.name.startswith(f'refit-{a.seed}-L{a.length}-')
            meta=read(point.parent/'identity.json')
            assert meta['seed']==a.seed and meta['length']==a.length
    if not a.worker:
        limits=dict(total_wall=7200,stage_wall=7200,total_CPU=7200,stage_CPU=7200,RSS_bytes=30*1024**3,event_bytes=768*1024**2)
        spec=dict(owner='local-paired-tail-review-20261128',start=time.time(),deadline=time.time()+7200,limits=limits,output=str(a.out),
                  input_hashes={str(p):sha(p) for p in (a.points or [inputs[a.seed][0]])},catalog=catalog_hash,action=a.action,
                  seed=a.seed,length=a.length,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(a.out.name+'.json')
        save(claim,spec);assert read(claim)==spec
        return local_supervisor.supervise(a.out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits)
    if a.action=='preflight':
        theta=source(a.seed)
        matrix(a.out,{f'L{n}':(theta,n,None) for n in (16,64)})
    elif a.action=='matrix':
        states={}
        for point in a.points:
            with np.load(point) as z:states[point.stem]=(z['theta'].copy(),a.length,z['raw'].copy())
        matrix(a.out,states)
    else:
        assert len(a.points)==1
        with np.load(a.points[0]) as z:net=model_at(z['theta'],a.length)
        physical_curves(a.out,a.points[0],model=net)
    return 0

if __name__=='__main__':sys.exit(main())
