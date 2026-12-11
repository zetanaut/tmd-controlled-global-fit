"""Signed physical TMDs on the established three slices, with direct fixed factors."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from fit import STAGE,ROOT,local_supervisor,m07_monotone_models,models,record,save,sha
from tmdlab import m07_intrinsic_cache as core
from tmdlab.io import digest
from tmdlab.m06_intrinsic_lowkt import approved_sampler, radial_rule

PROOF=(Path(os.environ['TMD_CHECKOUTS']) / 'tmd-m07i-full-tmd-implementation-20261027/analysis/m07i-full-tmd-implementation-20261027/fixed-authentication.json')
PROOF_HASH='2f51e80d9f3af9d66c64bf10df1d13fff40898c1457cf6777dd25d6c72fb6357'
spec=importlib.util.spec_from_file_location('cache_loader',ROOT/'scripts/run_m07_intrinsic_cache.py')
loader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)

class ProviderCalls:
    def __init__(self,out):
        self.out=out
        self.counts={}

    def __call__(self,kind,callback,*args,**kwargs):
        self.counts[kind]=self.counts.get(kind,0)+1
        return callback(*args,**kwargs)

    def emit(self,event,**fields):
        record(self.out,event,**fields)


def full_curves(sampled,rules,item,model,out,index):
    sample=core.Samples(sampled['b'],sampled['full_legs'].reshape(12,-1))
    pinned=json.loads((ROOT/'analysis/m06-intrinsic-lowkt-successor-20261026/slices.json').read_text())['accepted_campaign_spec']
    campaign=json.loads(loader.life.bound(pinned).read_text())
    row=json.loads(loader.life.bound(item['slice']['operator_metadata']).read_text())['metadata']['row']
    charge=ProviderCalls(out)
    if index==0:
        saved_path=STAGE/'20261127/measured-MC1-intrinsic-169-a02/slice0-additional-fixed.jsonl'
        extra=core.FixedCache(item['context'],item['context'])
        extra.load(dict(path=str(saved_path),sha256='e2add9ac961fb03878081deaf23229ed61671b7de4cbf1357ca3fe114c5e7bbe'))
        more=core.sample_model(extra,model,charge)
        merged={}
        for axis,values in [(sample.b,sample.values),(more['b'],more['full_legs'].reshape(12,-1))]:
            for j,value in enumerate(axis):merged[float(value)]=values[:,j]
        sample=core.Samples(np.asarray(list(merged)),np.stack(list(merged.values()),axis=1))
    with approved_sampler(row,[model,model],campaign,charge) as direct:
        direct.max_nodes=180000
        def compare_cached():
            test=np.array([sample.b[np.argmin(abs(sample.b-b))] for b in (.05,.55,1.6,8.,30.)])
            np.testing.assert_allclose(direct(test)[0],sample(test),rtol=1.e-10,atol=1.e-13)
        compare_cached()
        with (out/f'slice{index}-additional-fixed.jsonl').open('x') as journal:
            def write_node(b,mu,a,leg,log):
                journal.write(json.dumps(dict(b=b,mu=mu,a_s=a,canonical_legs=leg.tolist(),single_leg_log_R=log))+'\n')
            direct.on_fixed=write_node
            def values(b):
                cached = np.fromiter((float(v).hex() in sample.index for v in b), bool, count=len(b))
                if cached.all():
                    return sample(b)
                if not cached.any():
                    return direct(b)[0]
                result = np.empty((12, len(b)))
                result[:, cached] = sample(b[cached])
                result[:, ~cached] = direct(b[~cached])[0]
                return result
            def split_at_knots(function,a,b,**kwargs):
                kwargs['points']=np.union1d(kwargs['points'],model.incoming.grid.knots()[1:-1])
                return core.quad_vec(function,a,b,**kwargs)
            # On short b panels split at the same physical knots used by the
            # independent adaptive reference. Preserve all three Gauss orders,
            # the long-b rules, cutoffs, and existing pointwise error budget.
            boundaries = np.union1d(direct.crossings, model.incoming.grid.knots())
            short_rules = {
                (16., order): radial_rule(16., order, crossings=boundaries)
                for order in (96, 128, 192)
            }
            # The preserved short-only replay locates the remaining order
            # discrepancy above 16. Keep the shared Bessel phase panels and
            # cutoffs, with extra edges in the region where the model varies.
            phase_edges = core.previous.stable_edges(256., 1.)
            midpoints = (phase_edges[:-1] + phase_edges[1:]) / 2
            long_edges = np.union1d(boundaries[boundaries > 16.], midpoints[midpoints > 16.])
            long_rules = {
                (cut, order): core.previous.radial_rule(cut, order, 1., crossings=long_edges)
                for cut in core.previous.CUTS for order in core.previous.ORDERS
            }
            result = core.curves(values, rules | short_rules | long_rules, reference=split_at_knots)
        record(out,'provider',slice=index,counts=charge.counts,live_nodes=len(direct.cache))
    return result

def run(out,point,model=None):
    out.mkdir()
    assert sha(PROOF)==PROOF_HASH
    proof=json.loads(PROOF.read_text())
    assert proof['identity']==digest({k:v for k,v in proof.items() if k!='identity'})
    # load_inputs rehashes every original fixed record and quadrature rule before any model call.
    inputs=loader.load_inputs(proof)
    model=(m07_monotone_models.build() if model is None else model).double().eval()
    torch.set_num_threads(1)
    with np.load(point) as saved:
        models.put(model,saved['theta'])
        np.testing.assert_array_equal(models.flat(model),saved['theta'])
    result=[]
    for i,(cache,rules) in enumerate(inputs):
        charge=lambda kind,callback,*args,**kw: callback(*args,**kw)
        sampled=core.sample_model(cache,model,charge)
        curves=full_curves(sampled,rules,proof['slices'][i],model,out,i)
        np.savez_compressed(out/f'slice{i}.npz',**{k:v for k,v in curves.items() if isinstance(v,np.ndarray)})
        item=dict(slice=i,context=cache.context,passed=curves['passed'],valid=int(curves['curve_valid'].sum()),
                  pending=curves['pending_reference_nodes'])
        result.append(item)
        record(out,'slice',**item)
    save(out/'result.json',dict(point=str(point),sha256=sha(point),proof=PROOF_HASH,slices=result,
                                units='GeV^-2 per d2 partonic kT',pids=list(core.PIDS)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('point',type=Path)
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker:
        run(a.out,a.point)
    else:
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        limits=dict(total_wall=3600,stage_wall=3600,total_CPU=3600,stage_CPU=3600,RSS_bytes=8*1024**3,event_bytes=768*1024**2)
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(a.out.name+'.json')
        job=dict(owner='workstation-measured-intrinsic-20261127',start=time.time(),deadline=time.time()+3600,limits=limits,
                 output=str(a.out),point=str(a.point),sha256=sha(a.point),proof=PROOF_HASH,
                 commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip())
        save(claim,job)
        assert json.loads(claim.read_text())==job
        sys.exit(local_supervisor.supervise(a.out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits))
