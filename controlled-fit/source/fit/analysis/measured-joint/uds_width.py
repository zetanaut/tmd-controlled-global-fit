"""Joint u, d, s width test with six authenticated parent and frozen replays."""
import argparse
import sys

import numpy as np
import torch

from ds_width import (DAY as PREVIOUS, Data, K, PARENTS, WholeGuard, inputs, launch, models,
                      packet, parent, read, record, save, sha, tmd)
from fit import STAGE, m07_monotone_models
from refit_tail import TailFloor
from tmdlab.m06_intrinsic_lowkt import INCOMING

DAY = STAGE/'20261201'
FROZEN = DAY/'uds-frozen-a02'
WIDTHS = {'u': .16, 'd': .16, 's': .32}
EXTRA = {
    'MC1': {
        'd': ('ds-width-d-final-a08', 'ds-last-verified-MC1-d-a01', '4e2ea243f54459ba6e0c985fff624a3eba5cf8a68576d27b03094938e4bd319e'),
        's': ('ds-width-observable-profiles-a05', 'ds-verified-MC1-s-a01', '15137a4a4fe4a7d1f7097dba009393ae2304d97aba654ca5f8efacdfe6e4187e')},
    'MC2': {
        'd': ('ds-width-projected-recovery-a06/round02', 'ds-projected-verified-MC2-d-a01', '717b7320ccb157b08f7747898917d388d4860e0fc0cfd38dc2892b9d05304c8c'),
        's': ('ds-width-observable-profiles-a05', 'ds-verified-MC2-s-a01', 'dfb961873b19f36d8504d7fb65cf87170f9fdd04156dda55ff3f766361939b71')}}
LINES = [28,29,156]


class JointBoundary(TailFloor):
    def __init__(self, base, extra=('u','d','s')):
        super().__init__(base,16)
        t=self.rate_knots_squared
        strength=t.new_zeros(10)
        for name in extra:
            strength[INCOMING[{'u':2,'d':1,'s':3}[name]]]=WIDTHS[name]
        self.register_buffer('flavor_increment',strength[:,None]*(t/(4.+t)))

    def _rates(self,x,species):
        return super()._rates(x,species)+self.flavor_increment[species]


def joint_model(theta,extra=('u','d','s')):
    net=m07_monotone_models.build()
    net.incoming=JointBoundary(net.incoming,extra)
    models.put(net,theta)
    np.testing.assert_array_equal(models.flat(net),theta)
    return net.eval()


def origin(seed,fl):
    if fl=='u':
        return parent(seed), PREVIOUS/f'incoming-original-score-review-{seed}-a01', PARENTS[seed]
    run,review,pin=EXTRA[seed][fl]
    return PREVIOUS/run/f'{seed}-{fl}-{WIDTHS[fl]}'/'endpoint.npz', PREVIOUS/review, pin


def scan():
    FROZEN.mkdir()
    torch.set_num_threads(1)
    p=packet();data=Data(p);bank=WholeGuard(p);cache,rules=inputs()
    choices={}
    for seed in PARENTS:
        cases=[]
        for fl in ('u','d','s'):
            src,review,pin=origin(seed,fl)
            assert sha(src)==pin
            qa=read(review/'result.json')
            assert qa['admitted'] and qa['endpoint_sha256']==pin and qa['valid']==684
            with np.load(src) as z:theta=z['theta']
            control=joint_model(theta,('u',) if fl=='u' else ('u',fl))
            before=bank.raw_rules(control)
            assert bank.verdict(before)['admitted']
            with np.load(src) as z:
                for k,v in before.items():
                    np.testing.assert_allclose((v-z['role_'+k])*p['raw_error_scale'],0.,rtol=0.,atol=1e-7)
            with np.load(review/'curves/slice0.npz') as z:
                ix=[list(z['kT_GeV']).index(k) for k in K]
                np.testing.assert_allclose(tmd(control,cache,rules)['xf'],cache.context['x']*z['curves'][3:6][:,ix],atol=2e-10)
            net=joint_model(theta);raws=bank.raw_rules(net)
            verdict=bank.verdict(raws)
            scores={}
            for k in ['active','fine']:
                pred,_,r=data.model(raws[k])
                scores[k]=data.summarize(pred,r)
            vals=np.stack(list(raws.values()))
            low=vals.min(axis=0)
            failed={int(i) for v in verdict.get('positivity',{}).values() for name in ['nonpositive_raw_indices','raw_floor_failed_indices'] for i in v.get(name,[])}
            rank=[not verdict['admitted'],len(failed),len(verdict['failed_rules'])+len(verdict['failed_pairs']),
                  float(max(0.,-np.min(low*p['raw_error_scale']))),scores['active']['joint']]
            tag=f'{seed}-from-{fl}'
            point=FROZEN/(tag+'.npz')
            np.savez_compressed(point,theta=theta,raw=raws['active'],prediction=data.model(raws['active'])[0],
                                **{'role_'+k:v for k,v in raws.items()})
            result=dict(seed=seed,origin=fl,original=str(src),original_sha256=pin,point=str(point),sha256=sha(point),
                        scores=scores,tmd=tmd(net,cache,rules),rank=rank,failed_raw=sorted(failed),**verdict,
                        kaons={k:v[LINES].tolist() for k,v in raws.items()})
            save(FROZEN/(tag+'.json'),result);cases.append(result)
            record(FROZEN,'frozen',seed=seed,origin=fl,rank=rank,negative=sorted(failed))
        choices[seed]=min(cases,key=lambda v:v['rank'])
    save(FROZEN/'result.json',choices)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--worker',action='store_true');args=ap.parse_args()
    if args.worker:scan()
    else:
        limits=dict(total_wall=3600,stage_wall=3600,total_CPU=16000,stage_CPU=16000,RSS_bytes=76*1024**3,event_bytes=512*1024**2)
        sys.exit(launch(FROZEN,'simultaneous-frozen-controls',limits,widths=WIDTHS,other_parents={seed:{f:v[2] for f,v in cases.items()} for seed,cases in EXTRA.items()}))
