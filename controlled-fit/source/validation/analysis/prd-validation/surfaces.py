"""Direct fixed-Q proton x,kT grid, with common-scale and radial refinement."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0

ROOT = Path(__file__).resolve().parents[2]
HDD = (Path(os.environ['TMD_ARCHIVE']))
OUT = HDD/'staging/20261207/prd-proton-surface-a01'
REVIEW = HDD/'worktrees/m07j-12-fullkt-20261203'
NATIVE = (Path(os.environ['TMD_STUDY']))
MEMBERS = HDD/'worktrees/preliminary-uncertainties-20261207'
CENTRAL = HDD/'staging/20261204/uds-published-compare-a01'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def worker():
    import torch
    sys.path[:0]=[str(REVIEW/'analysis/measured-joint'),str(REVIEW),str(MEMBERS/'analysis/preliminary-members')]
    import early_four as s
    from control import Rate
    import evaluate as lib
    torch.set_num_threads(1)
    geom=lib.geometry()[0]
    x_anchor,z,rules=geom
    fixed_q=2.2893820126837725
    info=read(CENTRAL/'result.json')
    assert info['slices'][0]['Q']==fixed_q
    inputs=NATIVE/'run-output/m03o-w-campaign-20261009-attempt01/input-spec.json'
    assert sha(inputs)=='dba2917b7139a52a3b59765b37d26ef9189148354c121bceca578433d73735f5'
    ref=next(row for row in read(inputs)['common_plans'] if row['nf']==4 and row['set_name']=='NNFF10_PIp_nnlo')
    assert sha(ref['path'])==ref['sha256']
    cfg=read(Path(ref['path']))
    native=read(NATIVE/'analysis/h03-intake-20260924/manifest-v1.json')['native']
    assert sha(native['binary'])==native['binary_sha256']
    instance=C.CDLL(native['binary'])
    I,D,S,P=C.c_int,C.c_double,C.c_char_p,C.c_void_p
    create=lib.ffi(instance,'delivered_create',[I]*6+[D]*5+[S]*3,P)
    for leg in ('pdf','ff'): lib.bind_member(leg,0,cfg)
    handle=create(4,1,80,17,0,0,.253473767638242,1.51,np.nextafter(4.75,0),.003,.2,
                  cfg['pdf']['root'].encode(),cfg['ff']['root'].encode(),cfg['ff']['set_name'].encode())
    assert handle
    value=lib.ffi(instance,'delivered_value',[P,I,I,I,D,D,I],D)
    close=lib.ffi(instance,'delivered_close',[P],I)
    xs=np.unique(np.r_[np.linspace(.022,.410,31),x_anchor])
    ks=np.linspace(0,3,61)
    labels=list(info['selection'])
    assert len(labels)==22
    mu_grid=np.linspace(min(r[0].min() for r in rules),max(r[0].max() for r in rules),129)
    try:
        coeff=np.array([[[[value(handle,0,pid,n,x,m,0) for n in range(3)] for m in mu_grid]
                         for pid in (2,1)] for x in xs])
    finally:
        assert close(handle)==0
    assert np.isfinite(coeff).all()
    cache,_=s.loader.load_inputs(dict(s.read(s.PROOF),slices=s.read(s.PROOF)['slices'][:1]))[0]
    p=s.STAGE/'uds-fresh-review-MC4-radial-a01/curves/slice0-additional-fixed.jsonl'
    cache.load(dict(path=str(p),sha256=s.JOURNALS[0]))
    p=s.STAGE/'../20261127/measured-MC1-intrinsic-169-a02/slice0-additional-fixed.jsonl'
    cache.load(dict(path=str(p),sha256='e2add9ac961fb03878081deaf23229ed61671b7de4cbf1357ca3fe114c5e7bbe'))
    net=s.m07_monotone_models.build()
    net.incoming=s.DirectJointBoundary(net.incoming)
    net=net.double().eval()
    knots=net.incoming.grid.knots()
    edges=s.core.previous.stable_edges(256.,1.)
    split=np.union1d(knots[knots>16],((edges[1:]+edges[:-1])/2)[((edges[1:]+edges[:-1])/2)>16])
    resolutions=[]
    for step,order,tail,rule in zip((2,1),(128,192),(32,48),rules):
        b,w=s.radial_rule(16.,order,crossings=knots)
        bl,wl=s.core.previous.radial_rule(12288.,tail,1.,crossings=split)
        b,w=np.r_[b,bl[bl>16]],np.r_[w,wl[bl>16]]
        log=np.array([cache.records[v.hex()][2] for v in b])
        mu,a=rule[:2]
        c=CubicSpline(mu_grid[::step],coeff[:,:,::step],axis=2)(mu)
        series=c[:,:,:,0]+a*c[:,:,:,1]+a*a*c[:,:,:,2]
        basis=(xs[:,None,None]*series*w*b*np.exp(log)/(2*np.pi)).reshape(len(xs)*2,-1)
        with torch.no_grad():
            states=[]
            for label in labels:
                row=info['selection'][label]
                assert sha(row['point'])==row['sha256']
                with np.load(row['point']) as ck: s.models.put(net,ck['theta'])
                rate=Rate(net.incoming,np.repeat(xs,2),np.tile([s.INCOMING[2],s.INCOMING[1]],len(xs)))
                radial=rate.radial(b)
                logs=rate.logs(np.arange(len(xs)*2)[:,None],*radial)
                soft=net.cs(torch.from_numpy(b)).numpy()*np.log(fixed_q/3)
                val=(basis*np.exp(logs+soft))@j0(b[:,None]*ks)
                states.append(val.reshape(len(xs),2,len(ks)))
            resolutions.append(np.stack(states))
    delta=float(np.max(abs(resolutions[1]-resolutions[0])))
    assert np.isfinite(resolutions).all() and delta<1e-5,delta
    with np.load(CENTRAL/'slice0.npz') as ref:
        common=np.array([0,.1,.2,.5,1.,2.,3.])
        loc=[int(np.argmin(abs(ks-v))) for v in common]
        lref=[int(np.argmin(abs(ref['k']-v))) for v in common]
        np.testing.assert_allclose(ks[loc],ref['k'][lref],rtol=0,atol=1e-14)
        prior=ref['xf'][[list(ref['labels']).index(label) for label in labels]][:,:,lref]
        anchor=resolutions[1][:,np.searchsorted(xs,x_anchor)][:,:,loc]
        discrepancy=float(np.max(abs(prior-anchor)))
        assert discrepancy<1e-6,discrepancy
    OUT.mkdir()
    np.savez_compressed(OUT/'surface.npz',x=xs,k=ks,Q=fixed_q,labels=labels,pids=[2,1],curves=resolutions[1])
    (OUT/'result.json').write_text(json.dumps(dict(refinement=delta,anchor=discrepancy,nx=len(xs),nk=len(ks),starts=len(labels)),indent=2))

if __name__=='__main__':
    if '--worker' in sys.argv: worker()
    else:
        sys.path.insert(0,str(ROOT))
        from tmdlab.local_supervisor import supervise
        limits=dict(total_wall=1800,stage_wall=1800,total_CPU=2400,stage_CPU=2400,RSS_bytes=16*1024**3,event_bytes=256*1024**2)
        now=time.time()
        spec=dict(owner='prd-grid-cpu',host=os.uname().nodename,start=now,deadline=now+1800,limits=limits,
                  code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),output=str(OUT),
                  selection=sha(CENTRAL/'result.json'),native_worker=sha(MEMBERS/'analysis/preliminary-members/evaluate.py'))
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(OUT.name+'.json')
        with claim.open('x') as f:json.dump(spec,f)
        assert read(claim)==spec
        sys.exit(supervise(OUT,[sys.executable,__file__,OUT.name,'--worker'],limits=limits))
