"""Independent direct CPU replay and adaptive transforms for selected width endpoints."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from paired_review import (Data,ROOT,STAGE,catalog_hash,compare,compare_pairs,dy,local_supervisor,
                           model_at,packet,physical_curves,read,record,save,score_raw,sha,sidis)
from tail_screen import TailFloor

DAY=STAGE/'20261130'
CLAIMS=Path.home()/'.local/state/tmd-global-fit-lab/claims'

class AuditBoundary(TailFloor):
    def __init__(self,base,strength,flavor=None):
        super().__init__(base,16)
        self.strength=strength
        self.audit_channel=flavor

    def _rates(self,x,species):
        rates=super()._rates(x,species)
        t=self.rate_knots_squared
        shape=1.-4./(4.+t)
        u_rate=self.strength if self.audit_channel is None else .16
        rates=torch.where(species[:,None]==6,rates+u_rate*shape,rates)
        if self.audit_channel is not None:
            index={'d':5,'s':7}[self.audit_channel]
            rates=torch.where(species[:,None]==index,rates+self.strength*shape,rates)
        return rates

def run(out,point,strength,flavor=None,*,boundary=None):
    out.mkdir();torch.set_num_threads(1)
    with np.load(point) as z:theta,saved=z['theta'],z['raw']
    net=model_at(theta,0)
    net.incoming=AuditBoundary(net.incoming,strength,flavor) if boundary is None else boundary(net.incoming)
    physical_curves(out/'curves',point,model=net)
    curves=read(out/'curves/result.json')
    pack=packet();data=Data(pack);m=data.m
    bank=STAGE/'20261127/measured-joint-controls-a01'
    assert sha(bank/'index.json')==catalog_hash
    ix=read(bank/'index.json')
    assert ix['family']==pack['numerical_family_identity'] and ix['raw_ids']==list(m.raw_ids)
    for name,pin in ix['hashes'].items():assert sha(bank/name)==pin
    values=np.full(max(max(q) for q in ix['slots'].values())+1,np.nan)
    with torch.no_grad():
        for group in ix['groups']:
            a=bank/group['stem'];ids=group['ids']
            values[ids]=sidis(a,net) if group['kind']=='SIDIS' else dy(a,net,len(ids),group['kind']=='D0')
    assert np.isfinite(values).all()
    raws={k:values[v] for k,v in ix['slots'].items()}
    with np.load(point) as z:
        shifts={k:float(np.max(abs(v-z['role_'+k])*pack['raw_error_scale'])) for k,v in raws.items()}
    assert max(shifts.values())<1e-7
    process=np.array([e['kind'] for e in pack['manifest']['entries']]);sp=process[m.scored_raw_indices]
    whole=compare(pack,raws['fine'],{k:v for k,v in raws.items() if k!='fine'},process,sp)
    pairs=compare_pairs(pack,raws,pack['comparison_pairs'],process,sp)
    negative=[k for k,v in raws.items() if score_raw(pack,v)['status']!='admissible']
    stats={}
    for k in ['active','fine']:
        pred,_,r=data.model(raws[k])
        stats[k]=data.summarize(pred,r)
    valid=sum(v['valid'] for v in curves['slices'])
    save(out/'matrix.json',dict(whole=whole,pairs=pairs))
    result=dict(endpoint_sha256=sha(point),strength=strength,flavor=flavor,
                kaon_by_role={k:v[[28,29]].tolist() for k,v in raws.items()},scores=stats,raw_difference_sigma=shifts,
                negative_roles=negative,whole=whole['numerical_controls_passed'],pairs=pairs['passed'],
                valid=valid,admitted=bool(not negative and whole['numerical_controls_passed'] and
                                          pairs['passed'] and all(z['passed'] for z in curves['slices'])))
    save(out/'result.json',result)
    record(out,'reviewed',valid=valid,admitted=result['admitted'])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('point',type=Path);ap.add_argument('strength',type=float)
    ap.add_argument('--flavor',choices=['d','s'])
    ap.add_argument('--worker',action='store_true');a=ap.parse_args()
    out=DAY/a.name
    if a.worker:run(out,a.point,a.strength,a.flavor)
    else:
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        src=read(a.point.parent/'result.json')
        assert src['endpoint']==sha(a.point) and float(src['source'].rsplit('-',1)[-1])==a.strength
        assert src['source'].split('-')[-2]==(a.flavor or 'u')
        limits=dict(total_wall=3600,stage_wall=3600,total_CPU=5400,stage_CPU=5400,RSS_bytes=36*1024**3,event_bytes=512*1024**2)
        now=time.time()
        spec=dict(owner='workstation-damping-independent-audit',host=os.uname().nodename,start=now,deadline=now+3600,
                  limits=limits,revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  endpoint=sha(a.point),source=str(a.point),strength=a.strength,catalog=catalog_hash,output=str(out),flavor=a.flavor)
        claim=CLAIMS/(a.name+'.json');save(claim,spec);assert read(claim)==spec
        sys.exit(local_supervisor.supervise(out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits))
