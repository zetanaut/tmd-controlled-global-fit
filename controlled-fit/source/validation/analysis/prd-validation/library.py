"""Finite-library closure with full published covariance and a reprofiled D0 shape."""
from pathlib import Path
import subprocess
import json
import sys
import time
import os
import hashlib

import numpy as np
from scipy.linalg import solve_triangular

ROOT=Path(__file__).resolve().parents[2]
HDD=(Path(os.environ['TMD_ARCHIVE']))
OUT=HDD/'staging/20261207/prd-library-closure-a01'
CENTRAL=HDD/'staging/20261204/uds-published-compare-a01'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def run():
    sys.path.insert(0,str(ROOT/'analysis/experimental-replicas'))
    import replicas
    pack=replicas.load_central(replicas.ROOT)
    from control import Data
    model=Data(pack)
    metric=pack['metric']
    d0=pack['mapping'].d0_scored_indices
    records=json.loads((CENTRAL/'result.json').read_text())['selection']
    labels=list(records)
    predictions=[]
    for row in records.values():
        assert sha(row['point'])==row['sha256']
        with np.load(row['point']) as f:
            p,_,r=model.model(f['raw'])
            np.testing.assert_allclose(r@r/764,row['score'],atol=1e-8,rtol=0)
            np.testing.assert_allclose((p-f['prediction'])/metric.sqrtD,0,atol=1e-7)
            predictions.append(p)
    predictions=np.stack(predictions)
    def whiten(data):
        return solve_triangular(model.L,(data/metric.sqrtD).T,lower=True).T
    weighted=whiten(predictions)
    assert not metric.U[d0].any()
    shapes=weighted[:,d0]
    shapes=shapes/np.linalg.norm(shapes,axis=1)[:,None]
    rng=np.random.default_rng(2026120702)
    selections=[]; clean=[]; gaps=[]
    for i,y in enumerate(predictions):
        noise=rng.normal(size=(32,metric.n))*metric.sqrtD+rng.normal(size=(32,metric.U.shape[1]))@metric.U.T
        pseudo=whiten(np.vstack((y,y+noise)))
        amplitude=pseudo[:,d0]@shapes.T
        assert np.min(amplitude)>0
        delta=pseudo[:,None,:]-weighted[None,:,:]
        delta[:,:,d0]=pseudo[:,None,d0]-amplitude[:,:,None]*shapes
        dist=(delta**2).sum(axis=-1)
        assert dist[0,i]<1.e-16 and np.argmin(dist[0])==i
        selections.append(np.argmin(dist[1:],axis=1))
        dist[0,i]=np.inf
        j=int(np.argmin(dist[0]))
        clean.append(j);gaps.append(dist[0,j]/metric.n)
    with np.load(CENTRAL/'slice0.npz') as f:
        assert f['k'][0]==0
        peak=f['xf'][[list(f['labels']).index(l) for l in labels],:,0]
    choices=np.array(selections)
    bias=peak[choices]-peak[:,None,:]
    worst=int(np.argmax(abs(peak[clean,0]-peak[:,0])))
    OUT.mkdir()
    np.savez_compressed(OUT/'recovery.npz',labels=labels,choices=choices,heldout=clean,gap=gaps,peak=peak)
    (OUT/'result.json').write_text(json.dumps(dict(seed=2026120702,n_truth=len(labels),draws_per_truth=32,
       correct=int(np.sum(choices==np.arange(len(labels))[:,None])),rms_peak_error=np.sqrt((bias**2).mean(axis=(0,1))).tolist(),
       heldout_gap_median=float(np.median(gaps)),heldout_peak_max=np.max(abs(peak[clean]-peak),axis=0).tolist(),
       worst_u=[labels[worst],labels[clean[worst]]],worst_u_gap=gaps[worst]),indent=2))

if __name__=='__main__':
    if '--worker' in sys.argv:run()
    else:
        sys.path.insert(0,str(ROOT))
        from tmdlab.local_supervisor import supervise
        limits=dict(total_wall=600,stage_wall=600,total_CPU=900,stage_CPU=900,RSS_bytes=12*1024**3,event_bytes=128*1024**2)
        now=time.time()
        spec=dict(owner='prd-closure-cpu',host=os.uname().nodename,start=now,deadline=now+600,limits=limits,
             output=str(OUT),selection=sha(CENTRAL/'result.json'),seed=2026120702,draws=32,
             revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(OUT.name+'.json')
        with claim.open('x') as f:json.dump(spec,f)
        assert json.loads(claim.read_text())==spec
        sys.exit(supervise(OUT,[sys.executable,__file__,'--worker'],limits=limits))
