"""Guarded all-parameter relaxation at fixed incoming damping."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from incoming_scan import (DAY, ROOT, PINS, ScanBoundary, WholeGuard, inputs, model_at, models,
                           packet, point, read, record, save, sha, supervise, tmd)
from fit import direction
from guard_fit import run
from reference import TABLE_SHA

FROZEN=DAY/'incoming-damping-scan-a01'


class Profile:
    length=16

    def __init__(self, seed, strength, scope, parent_dir=None, stop_score=None):
        self.seed,self.strength,self.scope=seed,strength,scope
        self.tag=f'{seed}-{scope}-{strength:g}'
        self.parent_dir=parent_dir
        self.stop_score=stop_score
        self.warm_raw=(FROZEN/(self.tag+'.npz') if parent_dir is None else parent_dir/self.tag/'endpoint.npz')

    @property
    def source(self):
        if self.parent_dir is None:return read(FROZEN/(self.tag+'.json'))
        result=read(self.warm_raw.parent/'result.json')
        assert result['endpoint']==sha(self.warm_raw) and result['source']==self.tag
        return dict(admitted=result['verdict']['admitted'],scores=result['scores'])

    def boundary(self,base):
        return ScanBoundary(base,self.strength,self.scope)

    def physical_model(self, theta):
        return model_at(theta,self.strength,self.scope)

    def reached_shape(self, shapes):
        return shapes['xf'][1][0]<=2*.4374014794511357

    def record_rows(self, state):
        return {}

    def trial(self,state,x,v,step,out):
        new=x+step
        return new,state(new)

    def fit_direction(self,v,radius,out,i):
        return direction(v['J'],v['resid'],v['A'],v['margin'],radius)

    refresh_interval=4

    def relax(self,out,x,state,net,bank,data,steps):
        v=state(x,True,True)
        with np.load(self.warm_raw) as z:
            if hasattr(self,'verify_additional_controls'):
                self.verify_additional_controls(z,v,bank.pack)
            np.testing.assert_allclose((v['raw']-z['raw'])*bank.pack['raw_error_scale'],0,atol=1.e-7)
            np.testing.assert_allclose((v['fine_sidis']-z['role_fine'][:535])*bank.pack['raw_error_scale'][:535],0,atol=1.e-7)
        old=self.source['scores']['active']['joint']
        np.testing.assert_allclose(v['stats']['joint'],old,atol=1e-9)
        for seed in (41401,41402):
            vec=np.random.default_rng(seed).normal(size=len(x));vec/=np.linalg.norm(vec)
            eps=1.e-5
            a,b=(state(x+sign*eps*vec,allow_signed=True) for sign in (1,-1))
            err=[]
            for key,jac in [('resid','J'),('margin','A')]:
                measured=(a[key]-b[key])/(2*eps)
                err.append(float(np.linalg.norm(v[jac]@vec-measured)/max(1,np.linalg.norm(measured))))
            record(out,'derivative',seed=seed,errors=err)
            assert max(err)<2e-6
        models.put(net,x)
        history=[]
        target_point=None
        def persist(kind,i,x,z,verdict):
            p=out/f'{kind}-{i:03}.npz'
            np.savez_compressed(p,theta=x,raw=z['raw'],prediction=z['prediction'])
            item=dict(kind=kind,index=i,point=p.name,sha256=sha(p),whole=verdict,**z['stats'],**self.record_rows(z))
            history.append(item);record(out,kind,**item)

        admitted=self.source['admitted']
        record(out,'frozen',source=self.tag,admitted=admitted,**v['stats'])
        if admitted:persist('qualified',0,x,v,{'admitted':True,'frozen':True})
        radius=.3 if self.parent_dir is not None else .9
        # Generate internal feasibility proposals if the fixed-weight model is outside the physical domain.
        # Only a separately checked point can enter the fit history.
        for i in range(15):
            if admitted:break
            m=v['margin']
            target=.001
            near=m<target
            if not near.any():
                record(out,'missing-differentiable-control',source=self.tag)
                break
            A=v['A'][near]
            delta=m[near]-target
            # Regularized least-squares feasibility direction; retaining measured prediction changes as a tie breaker.
            scale=max(1.,np.linalg.norm(v['J'],ord='fro')/max(np.linalg.norm(A,ord='fro'),1.e-12))
            K=np.vstack((A,.02*v['J']/scale))
            rhs=np.r_[delta,np.zeros(len(v['J']))]
            gram=K@K.T
            damp=max(1e-8,1e-6*np.max(np.diag(gram)))
            dx=-K.T@np.linalg.solve(gram+damp*np.eye(len(gram)),rhs)
            dx*=min(1.,3./max(1e-14,np.linalg.norm(dx)))
            prev=float(np.linalg.norm(np.minimum(m-target,0)))
            for alpha in 2.**-np.arange(12):
                new=x+alpha*dx;z=state(new,allow_signed=True)
                violation=float(np.linalg.norm(np.minimum(z['margin']-target,0)))
                if violation>=prev*(1-1e-5*alpha):continue
                x=new;v=state(x,True,True)
                record(out,'feasibility-probe',iteration=i+1,violation=violation,minimum=float(v['margin'].min()))
                if v['margin'].min()>=0:
                    verdict=bank.check(net,v['raw'])
                    admitted=verdict['admitted']
                    record(out,'feasibility-review',**verdict)
                    if admitted:persist('qualified',0,x,v,verdict)
                break
            else:break
        accepted=0
        if admitted:
            for i in range(steps):
                if i and (i%self.refresh_interval==0):v=state(x,True)
                dx,active=self.fit_direction(v,radius,out,i)
                found=False
                new_control=False
                for alpha in 2.**-np.arange(13):
                    new,z=self.trial(state,x,v,alpha*dx,out)
                    if z is None or z['margin'].min()<0 or z['obj']>=v['obj']-1.e-9:continue
                    verdict=bank.check(net,z['raw'])
                    record(out,'candidate-check',step=i+1,alpha=float(alpha),**verdict)
                    if not verdict['admitted']:
                        collider=getattr(self,'collider',None)
                        if collider is not None and collider.needs_direction():
                            new_control=True
                            record(out,'new-collider-direction',new_controls=int(np.sum(collider.pending & ~collider.selected)))
                            break
                        continue
                    delta=new-x;norm=delta@delta
                    if norm<1e-24:break
                    for key,y in [('A','margin'),('J','resid')]:
                        z[key]=v[key]+np.outer(z[y]-v[y]-v[key]@delta,delta)/norm
                    x,v=new,z;accepted+=1;persist('qualified',accepted,x,v,verdict)
                    radius=min(4.,radius*(1.5 if alpha>=.5 else .75))
                    found=True;break
                if found and self.stop_score is not None and v['stats']['joint']<=self.stop_score:
                    model=models.flat(net)
                    current=tmd(self.physical_model(model),*inputs())
                    if self.reached_shape(current):
                        target_point=history[-1]
                        record(out,'target',joint=v['stats']['joint'],up0=current['xf'][1][0]);break
                if not found:
                    v=state(x,True)
                    if not new_control:
                        radius*=.33
                        if radius<.03:break
        if history:
            best=target_point or min(history,key=lambda row:row['joint'])
            with np.load(out/best['point']) as z:
                theta=z['theta']
            cpu=self.physical_model(theta)
            raw=bank.raw_rules(cpu);qa=bank.verdict(raw)
            assert qa['admitted']
            scores={}
            for role in ('active','fine'):
                prediction,_,resid=data.model(raw[role]);scores[role]=data.summarize(prediction,resid)
            np.testing.assert_allclose(best['joint'],scores['active']['joint'],atol=1e-8)
            shapes=tmd(cpu,*inputs())
            np.savez_compressed(out/'endpoint.npz',theta=theta,raw=raw['active'],prediction=data.model(raw['active'])[0],**{'role_'+k:v for k,v in raw.items()})
            result=dict(source=self.tag,selected=best,accepted=accepted,scores=scores,tmd=shapes,verdict=qa,endpoint=sha(out/'endpoint.npz'),history=history)
        else:result=dict(source=self.tag,accepted=0,history=history,reason='no qualified point from feasibility probes')
        save(out/'result.json',result)
        record(out,'cell-complete',source=self.tag,accepted=accepted,best=result.get('scores'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--cells',required=True);p.add_argument('--steps',type=int,required=True)
    p.add_argument('--parent-dir',type=Path);p.add_argument('--stop-score',type=float)
    p.add_argument('--worker',action='store_true')
    a=p.parse_args();out=DAY/a.name
    cases=[Profile(seed,float(strength),'u',a.parent_dir,a.stop_score) for seed,strength in (v.split(':') for v in a.cells.split(','))]
    if not a.worker:
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        limits=dict(total_wall=10800,stage_wall=10800,total_CPU=40000,stage_CPU=40000,RSS_bytes=88*1024**3,event_bytes=768*1024**2)
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        return supervise(out,'conditional-fit',limits,reference=TABLE_SHA,steps=a.steps,
                         cells=[c.tag for c in cases],conditional_parents={c.tag:sha(c.warm_raw) for c in cases} if a.parent_dir else {},stop_score=a.stop_score,zero_integration_job=sha(Path.home()/'.local/state/tmd-global-fit-lab/claims'/(FROZEN.name+'.json')))
    out.mkdir();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    bank=WholeGuard(packet());operators={}
    for case in cases:
        import time
        while not (FROZEN/(case.tag+'.json')).exists():
            receipt=read(FROZEN.with_suffix('.supervisor.json'))
            if receipt.get('exit_code') is not None or receipt.get('reason'):
                raise RuntimeError('frozen scan ended without selected reference')
            time.sleep(5)
        record(out,'frozen-input',cell=case.tag,raw_sha256=sha(case.warm_raw),metadata_sha256=sha(FROZEN/(case.tag+'.json')))
        run(out/case.tag,case.warm_raw if case.parent_dir else point(case.seed),a.steps,.25,case,verified_bank=bank,operator_cache=operators,profile=case)
    save(out/'result.json',{c.tag:read(out/c.tag/'result.json') for c in cases})

if __name__=='__main__':sys.exit(main())
