"""Forward-only response to two explicit one-sided incoming decay-rate floors."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from control import (ROOT,STAGE,Data,compare,compare_pairs,dy,local_supervisor,m07_monotone_models,
                     models,packet,record,save,score_raw,sha,sidis)
from intrinsic import run as physical_curves

stage=STAGE/'20261127'
parents={'MC1':('local-ref-MC1-l0-a01','3167ec124a3bcdfb8b999cd06f6af1cdf37f0cd6b0a0a4bdf0fdadb6be5f3d79'),
         'MC2':('local-ref-MC2-l0-a02','ac694ff681d56858375396c30bc2818c1e6cce7fd9b875cf0702b599307cb49e')}
catalog_hash='899e41e0527e50cc5854be482327599796811e400bfd9830ed77e79c5d30c0c2'

class TailFloor(m07_monotone_models.Boundary):
    def __init__(self,base,length):
        super().__init__(base.cfg,outgoing=False,grid=base.grid)
        self.load_state_dict(base.state_dict())
        squared=self.rate_knots_squared
        start=squared[torch.searchsorted(squared,64.)]
        end=squared[torch.searchsorted(squared,256.)]
        window=((squared-start)/(end-start)).clamp(0.,1.)
        self.register_buffer('minimum_rate',window/length**2)

    def _rates(self,fraction,species):
        rates=super()._rates(fraction,species)
        light=(species>=2)&(species<=7)
        return torch.where(light[:,None],torch.maximum(rates,self.minimum_rate),rates)

def model_at(theta,length):
    net=m07_monotone_models.build()
    models.put(net,theta)
    if length:
        net.incoming=TailFloor(net.incoming,length)
    np.testing.assert_array_equal(models.flat(net),theta)
    return net.eval()

def test_origin():
    base=m07_monotone_models.build()
    with torch.no_grad():base.incoming.raw_widths.fill_(-30.)
    x=models.flat(base);freq=torch.full((10,1),.2,dtype=torch.float64);sp=torch.arange(10)[:,None]
    b=torch.tensor([0.,.1,2.,8.,32.,64.,128.],dtype=torch.float64)[None,:]
    orig=base.incoming.log_multiplier(b,freq,sp)
    for length in (16,64):
        net=model_at(x,length)
        actual=net.incoming.log_multiplier(b,freq,sp)
        torch.testing.assert_close(actual[:,:4],orig[:,:4],rtol=0,atol=0)
        torch.testing.assert_close(actual[[0,1,8,9]],orig[[0,1,8,9]],rtol=0,atol=0)
        np.testing.assert_allclose((actual[2:8,-1]-actual[2:8,-2]).detach(),
                                   -(128**2-64**2)/length**2,rtol=3e-14)
        assert torch.all(actual<=orig+1.e-14)

@torch.no_grad()
def matrix(out,seed):
    out.mkdir();torch.set_num_threads(1)
    name,pin=parents[seed];point=stage/name/'endpoint.npz'
    assert sha(point)==pin
    with np.load(point) as z:theta=z['theta']
    nets={n:model_at(theta,n) for n in (0,64,16)}
    pack=packet();data=Data(pack);m=data.m;cache=stage/'measured-joint-controls-a01'
    assert sha(cache/'index.json')==catalog_hash
    catalog=json.loads((cache/'index.json').read_text())
    assert catalog['family']==pack['numerical_family_identity'] and catalog['raw_ids']==list(m.raw_ids)
    for filename,pin_hash in catalog['hashes'].items():assert sha(cache/filename)==pin_hash
    slots=catalog['slots']
    terms={k:np.empty(max(max(v) for v in slots.values())+1) for k in nets}
    for group in catalog['groups']:
        stem=cache/group['stem'];ids=group['ids']
        for length,net in nets.items():
            terms[length][ids]=sidis(stem,net) if group['kind']=='SIDIS' else dy(stem,net,len(ids),group['kind']=='D0')
        record(out,'group',stem=group['stem'])
    processes=np.array([e['kind'] for e in pack['manifest']['entries']]);sp=processes[m.scored_raw_indices]
    previous=stage/(name+'-matrix')/'endpoint-raw.npz'
    stats={}
    with np.load(previous) as archived:
        for length,raw_values in terms.items():
            raw={role:raw_values[ix] for role,ix in slots.items()}
            if length==0:
                for role,value in raw.items():np.testing.assert_allclose((value-archived[role])*pack['raw_error_scale'],0.,atol=1e-7)
            whole=compare(pack,raw['fine'],{k:v for k,v in raw.items() if k!='fine'},processes,sp)
            pairs=compare_pairs(pack,raw,pack['comparison_pairs'],processes,sp)
            standard,_,r=data.model(raw['active']);old,_,_=data.model(archived['active'])
            scores=data.summarize(standard,r);scores['fine']=float(np.mean(data.model(raw['fine'])[2]**2))
            bad=[k for k,v in raw.items() if score_raw(pack,v)['status']!='admissible']
            pulls=(standard-old)/data.metric.sigma
            stats[length]=dict(scores=scores,whole=bool(whole['numerical_controls_passed']),pairs=bool(pairs['passed']),
                   failed_controls=[k for k,v in whole['controls'].items() if not v['passed']],
                   nonpositive_roles=bad,maximum_scored_prediction_shift_sigma=float(max(abs(pulls))),
                   rms_scored_prediction_shift_sigma=float(np.sqrt(np.mean(pulls**2))))
            np.savez_compressed(out/f'raw-{length}.npz',**raw)
    save(out/'result.json',dict(seed=seed,parent=pin,studies=stats))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('test','matrix','curves'));ap.add_argument('seed',choices=parents,nargs='?')
    ap.add_argument('--length',type=int,choices=(16,64));ap.add_argument('--worker',action='store_true')
    a=ap.parse_args()
    if a.action=='test':
        test_origin();sys.exit(0)
    name,pin=parents[a.seed];point=stage/name/'endpoint.npz'
    assert sha(point)==pin and (a.action=='curves')==(a.length is not None)
    out=stage/('local-tail-'+a.seed+'-'+a.action+(f'-L{a.length}' if a.length else '')+'-a01')
    if a.worker:
        if a.action=='matrix':matrix(out,a.seed)
        else:
            with np.load(point) as z:net=model_at(z['theta'],a.length)
            physical_curves(out,point,model=net)
    else:
        limits=dict(total_wall=2400,stage_wall=2400,total_CPU=2400,stage_CPU=2400,RSS_bytes=(30 if a.action=='matrix' else 9)*1024**3,event_bytes=512*1024**2)
        spec=dict(owner='local-tail-sensitivity-20261127',start=time.time(),deadline=time.time()+2400,limits=limits,
                  parent=pin,seed=a.seed,action=a.action,length=a.length,catalog=catalog_hash,output=str(out),
                  commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(out.name+'.json')
        save(claim,spec);assert json.loads(claim.read_text())==spec
        sys.exit(local_supervisor.supervise(out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits))
