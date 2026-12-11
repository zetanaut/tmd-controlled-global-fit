"""Scan a fixed additive incoming transverse decay rate at the two weighted endpoints."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from control import packet
from fit import Data, ROOT, STAGE, local_supervisor, m07_monotone_models, models, record, save, sha
from refit_tail import TailFloor
from whole_guard import WholeGuard, CATALOG
from tmdlab import m07_intrinsic_cache as core

DAY=STAGE/'20261130'
PREVIOUS=STAGE/'20261129'
PINS={'MC1':'214cd5e82a3bade9c3929296e43abb3cee7abb6b4f4d3e0d13d94713c483166f',
      'MC2':'da6cef5af748a140c9477f7fc819c10acbcf33d370d1cdb65e2f5db1ba148559'}
PROOF=(Path(os.environ['TMD_CHECKOUTS']) / 'tmd-m07i-full-tmd-implementation-20261027/analysis/m07i-full-tmd-implementation-20261027/fixed-authentication.json')
PROOF_PIN='2f51e80d9f3af9d66c64bf10df1d13fff40898c1457cf6777dd25d6c72fb6357'
STRENGTHS=(0.,.0005,.0025,.01,.04,.16,.64)
K=np.array([0.,.1,.2,.3])
CLAIMS=Path.home()/'.local/state/tmd-global-fit-lab/claims'


def read(path):
    return json.loads(path.read_text())


def point(seed):
    p=PREVIOUS/'strong-distance-a01'/(seed+'-w025')/'endpoint.npz'
    assert sha(p)==PINS[seed]
    return p


class ScanBoundary(TailFloor):
    def __init__(self,base,strength,scope):
        super().__init__(base,16)
        if scope not in ('u','light') or strength<0:raise ValueError('invalid damping scan')
        self.scope=scope
        t=self.rate_knots_squared
        self.register_buffer('extra_rate',strength*t/(4.+t))

    def _rates(self,x,species):
        mask=species==6 if self.scope=='u' else (species>=2)&(species<=7)
        return super()._rates(x,species)+mask[:,None]*self.extra_rate


def model_at(theta,strength,scope):
    net=m07_monotone_models.build()
    net.incoming=ScanBoundary(net.incoming,strength,scope)
    models.put(net,theta)
    np.testing.assert_array_equal(theta,models.flat(net))
    return net.eval()


def inputs():
    assert sha(PROOF)==PROOF_PIN
    evidence=read(PROOF)
    module_spec=importlib.util.spec_from_file_location('cache_loader',ROOT/'scripts/run_m07_intrinsic_cache.py')
    loader=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(loader)
    return loader.load_inputs(dict(physics_identity=evidence['physics_identity'],slices=evidence['slices'][:1]))[0]


def tmd(net,cache,rules):
    sampled=core.sample_model(cache,net,lambda kind,func,*args:func(*args))
    source=core.Samples(sampled['b'],sampled['full_legs'].reshape(12,-1))
    def curve(short,long,cut):
        b,w=rules[16.,short]
        val=core.hankel(source(b)[3:6],b,w,K)
        b,w=rules[cut,long];sel=b>16.
        return cache.context['x']*(val+core.hankel(source(b[sel])[3:6],b[sel],w[sel],K))
    center=curve(192,48,12288.)
    envelope=abs(center-curve(128,32,12288.))+abs(center-curve(192,48,8192.))
    return dict(flavors=['d','u','s'],k=K.tolist(),xf=center.tolist(),order_cut_shift=envelope.tolist())


def scan(out):
    out.mkdir()
    torch.set_num_threads(1)
    pack=packet();data=Data(pack)
    guard=WholeGuard(pack);cache,rules=inputs()
    results={}
    for seed in PINS:
        with np.load(point(seed)) as z:theta,raw=z['theta'],z['raw']
        for scope,grid in [('u',STRENGTHS),('light',(.01,.16,.64))]:
            for strength in grid:
                tag=f'{seed}-{scope}-{strength:g}'
                net=model_at(theta,strength,scope)
                roles=guard.raw_rules(net)
                verdict=guard.verdict(roles)
                scores={}
                for role in ('active','fine'):
                    pred,_,r=data.model(roles[role])
                    scores[role]=data.summarize(pred,r)
                if not strength:
                    np.testing.assert_allclose((roles['active']-raw)*pack['raw_error_scale'],0,atol=1e-7)
                    old=read(PREVIOUS/f'strong-distance-{seed}-w025-matrix-a01/result.json')['endpoint']
                    assert verdict['admitted'] and old['admitted']
                    for role,vals in scores.items():
                        for k,v in vals.items():np.testing.assert_allclose(v,old['scores'][role][k],atol=5e-9)
                    parent=data.model(roles['active'])[0]
                shapes=tmd(net,cache,rules)
                if not strength:
                    with np.load(PREVIOUS/f'strong-distance-{seed}-w025-curves-a01/slice0.npz') as z:
                        ix=[list(z['kT_GeV']).index(k) for k in K]
                        np.testing.assert_allclose(shapes['xf'],cache.context['x']*z['curves'][3:6][:,ix],atol=1e-10,rtol=1e-11)
                pred=data.model(roles['active'])[0]
                np.savez_compressed(out/(tag+'.npz'),theta=theta,raw=roles['active'],fine=roles['fine'],
                                    prediction=pred,delta_prediction=pred-parent,**{'role_'+k:v for k,v in roles.items()})
                result=dict(tag=tag,seed=seed,scope=scope,strength=strength,scores=scores,**verdict,tmd=shapes)
                save(out/(tag+'.json'),result);results[tag]=result
                record(out,'cell',tag=tag,joint=scores['active']['joint'],admitted=verdict['admitted'],up0=shapes['xf'][1][0])
    save(out/'result.json',results)


def supervise(out,action,limits,**spec):
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
    now=time.time()
    doc=dict(owner='workstation-incoming-damping-profile',host=os.uname().nodename,start=now,
             deadline=now+limits['total_wall'],limits=limits,mode=action,output=str(out),parents=PINS,catalog=CATALOG,
             proof=PROOF_PIN,revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),**spec)
    claim=CLAIMS/(out.name+'.json')
    save(claim,doc);assert read(claim)==doc
    return local_supervisor.supervise(out,[sys.executable,*sys.argv,'--worker'],limits=limits)


if __name__=='__main__':
    par=argparse.ArgumentParser();par.add_argument('run_name');par.add_argument('--worker',action='store_true')
    a=par.parse_args();out=DAY/a.run_name
    if a.worker:scan(out)
    else:
        limits=dict(total_wall=3600,stage_wall=3600,total_CPU=12000,stage_CPU=12000,
                    RSS_bytes=72*1024**3,event_bytes=512*1024**2)
        sys.exit(supervise(out,'frozen-scan',limits))
