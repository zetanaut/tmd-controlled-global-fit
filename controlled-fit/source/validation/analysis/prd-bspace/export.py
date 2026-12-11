"""Evaluate the frozen 22-start sample on authenticated impact-parameter nodes."""
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HDD=(Path(os.environ['TMD_ARCHIVE']))
REVIEW=HDD/'worktrees/m07j-12-fullkt-20261203'
CENTRAL=HDD/'staging/20261204/uds-published-compare-a01'
OUTPUT=HDD/'staging/20261207/prd-bspace-ensemble-a01'

def worker():
    import torch
    sys.path[:0]=[str(REVIEW/'analysis/measured-joint'),str(REVIEW)]
    import early_four as s
    torch.set_num_threads(1)
    assert s.sha(s.PROOF)==s.PROOF_HASH
    meta=s.read(CENTRAL/'result.json')
    proof=s.read(s.PROOF)
    inputs=s.loader.load_inputs(dict(proof,slices=proof['slices'][:2]))
    OUTPUT.mkdir()
    audit=[]
    for i,(cache,_) in enumerate(inputs):
        cache.load(dict(path=str(s.STAGE/f'uds-fresh-review-MC4-radial-a01/curves/slice{i}-additional-fixed.jsonl'),sha256=s.JOURNALS[i]))
        if i==0:
            cache.load(dict(path=str(s.STAGE/'../20261127/measured-MC1-intrinsic-169-a02/slice0-additional-fixed.jsonl'),sha256='e2add9ac961fb03878081deaf23229ed61671b7de4cbf1357ca3fe114c5e7bbe'))
        nodes=np.sort(np.fromiter((float.fromhex(k) for k in cache.records),float))
        b=np.unique([nodes[np.argmin(abs(nodes-t))] for t in np.linspace(0,10,241)])
        x,z,Q=(cache.context[k] for k in ('x','z','Q_GeV'))
        fixed,log=cache.operands(b); bt=torch.from_numpy(b)
        sets=[]; boundaries=[]; kernels=[]
        with np.load(CENTRAL/f'slice{i}.npz') as ref:
            labels=ref['labels']; k=np.array([0.,.1,.2,.5,1.,2.,3.])
            indices=np.searchsorted(ref['k'],k);np.testing.assert_array_equal(ref['k'][indices],k)
            errors=[]
            for n,label in enumerate(labels):
                rec=meta['selection'][str(label)]
                assert s.sha(Path(rec['point']))==rec['sha256']
                net=s.m07_monotone_models.build(); net.incoming=s.DirectJointBoundary(net.incoming)
                with np.load(rec['point']) as f:s.models.put(net,f['theta'])
                net=net.double().eval()
                fields=[]; bounds=[]
                with torch.no_grad():
                    soft=net.cs(bt).numpy()
                    for j,(leg,y) in enumerate(((net.incoming,x),(net.outgoing,z))):
                        logbd=np.stack([leg.log_multiplier(bt,torch.full_like(bt,y),torch.full((len(b),),s.INCOMING[pid])).numpy()
                                        for pid in s.core.PIDS])
                        bounds.append(np.exp(logbd))
                        fields.append(y*fixed[j]*np.exp(logbd+log+soft*np.log(Q/3.)))
                assert np.isfinite(fields).all() and np.isfinite(soft).all()
                sets.append(fields);boundaries.append(bounds);kernels.append(soft)
                knots=net.incoming.grid.knots()
                b1,w1=s.radial_rule(16.,192,crossings=knots)
                edges=s.core.previous.stable_edges(256.,1.)
                mids=(edges[1:]+edges[:-1])/2
                b2,w2=s.core.previous.radial_rule(12288.,48,1.,crossings=np.union1d(knots[knots>16],mids[mids>16]))
                bb=np.r_[b1,b2[b2>16]];ww=np.r_[w1,w2[b2>16]]
                v=x*s.hankel(s.incoming(cache,bb,net),bb,ww,k)
                refv=ref['xf'][n][:,indices]
                np.testing.assert_allclose(v,refv,rtol=1e-8,atol=1e-10)
                errors.append(float(abs(v-refv).max()))
        np.savez_compressed(OUTPUT/f'slice{i}.npz',full=sets,boundary=boundaries,kernel=kernels,b=b,labels=labels,
                            pids=s.core.PIDS,x=x,z=z,Q=Q)
        audit.append(dict(x=x,z=z,Q=Q,closure=max(errors),starts=len(sets),nodes=len(b)))
    (OUTPUT/'result.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':
    if '--worker' in sys.argv:worker()
    else:
        sys.path.insert(0,str(ROOT))
        from tmdlab.local_supervisor import supervise
        limits=dict(total_wall=900,stage_wall=900,total_CPU=1200,stage_CPU=1200,RSS_bytes=8*1024**3,event_bytes=256*1024**2)
        now=time.time()
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(OUTPUT.name+'.json')
        spec=dict(owner='workstation-prd-bspace',host=socket.gethostname(),start=now,deadline=now+900,limits=limits,
                  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source=str(CENTRAL),
                  reviewed_code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REVIEW,text=True).strip(),output=str(OUTPUT))
        with claim.open('x') as f:json.dump(spec,f)
        assert json.loads(claim.read_text())==spec
        sys.exit(supervise(OUTPUT,[sys.executable,__file__,'--worker'],limits=limits))
