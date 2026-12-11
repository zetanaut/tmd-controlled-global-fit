"""Independent proton d or s width changes on the qualified small-u parents."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from incoming_scan import (CATALOG, CLAIMS, DAY, K, PROOF_PIN, ROOT, Data, ScanBoundary,
                           WholeGuard, inputs, local_supervisor, m07_monotone_models,
                           models, packet, read, record, save, sha, tmd)
from tmdlab.m06_intrinsic_lowkt import INCOMING

PARENTS = {'MC1':'2da62da4db3780370a1b318466cc7ed2564317ec668c357ffad8dc3d67516d1c',
           'MC2':'456af620067bc272198cf60d36f0f3f3784f0fdfda4733a297b6d8a1bde6e167'}
PID = {'d':1, 's':3}
REF = {'d':.2214557447,'s':.00938234334,'u':.4374014795}
GRID = (.04,.16,.32,.64)
FROZEN = DAY/'ds-width-frozen-a01'
ROWS = [28,29]


def parent(seed):
    path = DAY/'incoming-damping-original-score-a01'/(seed+'-u-0.16')/'endpoint.npz'
    assert sha(path) == PARENTS[seed]
    return path


class FlavorBoundary(ScanBoundary):
    def __init__(self, base, flavor, strength):
        super().__init__(base,.16,'u')
        if flavor not in PID or not np.isfinite(strength) or strength < 0:
            raise ValueError('invalid flavor or rate increment')
        self.target_species = INCOMING[PID[flavor]]
        t = self.rate_knots_squared
        self.register_buffer('flavor_rate',strength*t/(4.+t))

    def _rates(self,x,species):
        return super()._rates(x,species) + (species==self.target_species)[:,None]*self.flavor_rate


def model(theta, flavor, strength):
    net = m07_monotone_models.build()
    net.incoming = FlavorBoundary(net.incoming,flavor,strength)
    models.put(net,theta)
    return net.eval()


def row_report(data,roles):
    result = {}
    for row,line in zip(ROWS,[345,346],strict=True):
        ident = data.m.raw_ids[row]
        assert ident.endswith('hermes.proton.zxpt-3D.vmsub.mults_kminus.list:line'+str(line))
        idx, = np.flatnonzero(data.n == row)
        assert not data.ratio[idx]
        by_role = {k:float(v[row]) for k,v in roles.items()}
        result[str(line)] = dict(id=ident,datum=float(data.metric.data[idx]),values=by_role,
                                 minimum=min(by_role.values()))
    return result


def launch(out,mode,limits,**spec):
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
    now = time.time()
    doc = dict(owner='workstation-ds-width',host=os.uname().nodename,start=now,limits=limits,
               deadline=now+limits['total_wall'],mode=mode,output=str(out),parents=PARENTS,
               u_strength=.16,floor_length=16,catalog=CATALOG,proof=PROOF_PIN,
               revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),**spec)
    claim = CLAIMS/(out.name+'.json')
    save(claim,doc)
    assert read(claim)==doc
    return local_supervisor.supervise(out,[sys.executable,*sys.argv,'--worker'],limits=limits)


def scan(out):
    out.mkdir()
    torch.set_num_threads(1)
    pack=packet()
    data=Data(pack)
    guard=WholeGuard(pack)
    cache,rules=inputs()
    results={}
    for seed in PARENTS:
        checkpoint=parent(seed)
        with np.load(checkpoint) as z:
            theta=z['theta']
        for flavor,grid in [('d',(0.,*GRID)),('s',GRID)]:
            for strength in grid:
                tag=f'{seed}-{flavor}-{strength:g}'
                net=model(theta,flavor,strength)
                roles=guard.raw_rules(net)
                verdict=guard.verdict(roles)
                scores={}
                for role in ('active','fine'):
                    pred,_,r=data.model(roles[role])
                    scores[role]=data.summarize(pred,r)
                shapes=tmd(net,cache,rules)
                if not strength:
                    with np.load(checkpoint) as z:
                        for k,v in roles.items():
                            np.testing.assert_allclose((v-z['role_'+k])*pack['raw_error_scale'],0,atol=1e-7)
                    review=DAY/f'incoming-original-score-review-{seed}-a01'
                    previous=read(review/'result.json')
                    assert verdict['admitted'] and previous['admitted']
                    for k in scores:
                        np.testing.assert_allclose(scores[k]['joint'],previous['scores'][k]['joint'],atol=1e-9,rtol=0)
                    with np.load(review/'curves/slice0.npz') as z:
                        ix=[list(z['kT_GeV']).index(k) for k in K]
                        np.testing.assert_allclose(shapes['xf'],cache.context['x']*z['curves'][3:6][:,ix],atol=1e-10)
                np.savez_compressed(out/(tag+'.npz'),theta=theta,raw=roles['active'],
                                    **{'role_'+k:v for k,v in roles.items()})
                result=dict(source=tag,seed=seed,flavor=flavor,strength=strength,scores=scores,
                            rows=row_report(data,roles),tmd=shapes,**verdict)
                save(out/(tag+'.json'),result)
                results[tag]=result
                record(out,'cell',tag=tag,admitted=verdict['admitted'],joint=scores['active']['joint'],
                       peaks=[v[0] for v in shapes['xf']])
    save(out/'result.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true')
    a=p.parse_args()
    if a.worker:scan(FROZEN)
    else:
        limits=dict(total_wall=3600,stage_wall=3600,total_CPU=12000,stage_CPU=12000,
                    RSS_bytes=72*1024**3,event_bytes=512*1024**2)
        sys.exit(launch(FROZEN,'frozen',limits,grid=list(GRID)))
