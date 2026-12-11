"""Generate constrained joint proposals and retain them for independent full-family admission."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.linalg import solve_triangular
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"analysis/n1-dy-target"))
from experiment import (CURRENT,GPU,STAGE,bound,checked,describe_joint,family,local_supervisor,
                        m07_monotone_models,m07j_runi_overlay,models,record,save,sha,transform)
from operators import assemble as dy_groups
from nodes import assemble as sidis_groups,evaluate
from tmdlab.f01_evaluator import FitObjective
from tmdlab.m02_metric import WorkingLikelihood
from tmdlab.pv17_feasibility_constraints import ConstraintMap

SOURCE="db96379e7b89627ca05cbf54af981bf05c16c62dc9f1eb2a536c706fbfe9c85b"
LIMITS=dict(total_wall=14400,total_CPU=14400,stage_wall=14400,stage_CPU=14400,RSS_bytes=78*1024**3,event_bytes=768*1024**2)
MAX=1800
MU=1.e-6


class Data:
    def __init__(self,pack):
        self.pack=pack
        self.m=pack['mapping']
        met=self.metric=pack['metric']
        self.n=np.asarray(self.m.scored_raw_indices)
        self.d=np.asarray(self.m.denominator_indices)
        self.ratio=self.d>=0
        self.C=np.eye(764)+met.W@met.W.T
        self.L=np.linalg.cholesky(self.C)
        self.process={}
        names=np.asarray(self.m.scored_ids)
        for group,mask in dict(DY=np.array(['/DY.' in x for x in names]),SIDIS=np.array(['/DY.' not in x for x in names]),
                HERMES=np.array(['hermes.' in x for x in names]),COMPASS=self.ratio).items():
            self.process[group]=(mask,np.linalg.cholesky(self.C[np.ix_(mask,mask)]))

    def model(self,raw):
        p,pr=transform(raw,self.m,self.pack['d0'],require_positive=False)
        r=solve_triangular(self.L,(p-self.metric.data)/self.metric.sqrtD,lower=True)
        return p,pr,r

    def derivative(self,p,pr,D):
        G=D[self.n].copy()
        i,d=self.ratio,self.d[self.ratio]
        G[i]=(G[i]-p[i,None]*D[d])/self.last_raw[d,None]
        G[self.m.d0_scored_indices]=pr.prediction_jacobian_N@D[self.m.d0_raw_indices]
        return G,solve_triangular(self.L,G/self.metric.sqrtD[:,None],lower=True)

    def summarize(self,p,r):
        out=dict(joint=float(r@r/764))
        for k,(mask,L) in self.process.items():
            rr=solve_triangular(L,((p-self.metric.data)/self.metric.sqrtD)[mask],lower=True)
            out[k]=float(rr@rr/len(rr))
        return out


def direction(J,r,A,margin,radius):
    # Project a damped least-squares proposal onto the local physical inequalities.
    eigen,u=np.linalg.eigh(J@J.T)
    eigen=np.maximum(eigen,0.)
    rhs=u.T@r
    damping=max(1.e-10,eigen[-1]*1.e-11)
    while np.sum(eigen*(rhs/(eigen+damping))**2)>radius**2:
        damping*=2.
    free=-J.T@(u@(rhs/(eigen+damping)))
    dx=free
    active=[]
    # Positive interior buffer eases curvature at the very smallest raw kaon margins.
    lower=-.8*margin+.0001*np.exp(-np.maximum(margin,0.)/.0001)
    for _ in range(48):
        gap=A@dx-lower
        row=int(np.argmin(gap))
        if gap[row]>=-1e-10 or row in active: break
        active.append(row)
        B=A[active]
        z=u.T@(J@B.T)
        action=(B.T-J.T@(u@(z/(eigen[:,None]+damping))))/damping
        # A raw and its directly scored multiplicity can be the same inequality.
        gain=np.linalg.lstsq(B@action,lower[active]-B@free,rcond=1e-12)[0]
        dx=free+action@gain
    norm=np.linalg.norm(dx)
    return dx*min(1.,radius/max(norm,1e-200)),active


def run(out):
    out.mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    gp=torch.cuda.get_device_properties(0)
    assert str(gp.uuid).lower().removeprefix('gpu-')==GPU
    torch.cuda.set_per_process_memory_fraction(21*1024**3/gp.total_memory)
    report=checked(CURRENT/'report.json')
    pack=m07j_runi_overlay.load(report['source_view'],report['family_acceptance'],family.load)
    assert pack['numerical_family_identity'].startswith('23861a88')
    m=pack['mapping']
    data=Data(pack)
    state=checked(CURRENT/'final-state.json')
    src=bound(state['arrays'])
    assert sha(src)==SOURCE
    with np.load(src) as f:
        theta,saved,refgradient,p0=[f[state['value'][k]['array']] for k in ('theta','raw','gradient','prediction')]
    net=m07_monotone_models.build().cuda()
    models.put(net,theta)
    std=sidis_groups(pack['manifest'],net)
    fine=sidis_groups(pack['manifests']['fine'],net)
    dy=dy_groups(pack['manifest'],np.arange(535,828))
    record(out,'operators',active_sidis=len(std),fine_sidis=len(fine),dy=len(dy))
    def value(x,jac=False):
        models.put(net,x)
        s,ds=evaluate(std,net,535,jac)
        d,dd=evaluate(dy,net,293,jac)
        return np.r_[s,d],np.vstack((ds,dd)) if jac else None
    def fine_sidis(x):
        models.put(net,x)
        return evaluate(fine,net,535)[0]

    raw,D=value(theta,True)
    fraw=fine_sidis(theta)
    p,pr,r=data.model(raw)
    np.testing.assert_allclose((raw-saved)*pack['raw_error_scale'],0.,atol=1e-7)
    np.testing.assert_allclose((p-p0)/data.metric.sigma,0.,atol=1e-7)
    with np.load(STAGE/'20261124/common-764-a03/MC1-fine.npz') as f:
        np.testing.assert_allclose((fraw-f['raw'][:535])/m.raw_sigma[:535],0.,atol=1e-7)
    data.last_raw=raw
    G,J=data.derivative(p,pr,D)
    obj=FitObjective(WorkingLikelihood(data.metric,m,pack['d0'],device='cpu'))
    score=obj.score(raw,MU,cotangent=True)
    pred_grad=G.T@(data.metric.solve(p-data.metric.data)/764.-MU/(764*(p-1e-8*data.metric.sigma)))
    err=float(np.max(np.abs(pred_grad-refgradient)))
    chain=float(np.max(np.abs(D.T@score['cotangent']-pred_grad)))
    record(out,'initial_replay',gradient_max=err,independent_cotangent_error=chain,
           max_raw_sigma=float(np.max(abs(raw-saved)*pack['raw_error_scale'])),**data.summarize(p,r))
    assert err<1e-7 and chain<1e-7
    for seed in (20261127,20261128):
        v=np.random.default_rng(seed).normal(size=len(theta))
        v/=np.linalg.norm(v)
        for eps in (2e-5,1e-5):
            a,_=value(theta+eps*v); b,_=value(theta-eps*v)
            exact=(a-b)/(2*eps)
            raw_err=np.linalg.norm((D@v-exact)*pack['raw_error_scale'])/max(1.,np.linalg.norm(exact*pack['raw_error_scale']))
            rp=data.model(a)[2]; rm=data.model(b)[2]
            mapped_err=np.linalg.norm(J@v-(rp-rm)/(2*eps))/max(1.,np.linalg.norm(J@v))
            chain_err=abs(float((exact-D@v)@score['cotangent']))
            record(out,'directional',seed=seed,eps=eps,raw=float(raw_err),mapped=float(mapped_err),chain=chain_err)
            assert max(raw_err,mapped_err,chain_err)<2e-6
    deadline=time.monotonic()+LIMITS['total_wall']-800
    radius=1.; step=0; refresh=0; calls=9
    def snapshot(label):
        np.savez(out/(label+'.npz'),theta=theta,raw=raw,fine_sidis=fraw,prediction=p)
    def merit(p,r):
        return float(r@r-2*MU*np.sum(np.log(p/data.metric.sigma-1e-8)))
    snapshot('initial')
    history=[float(r@r/764)]
    reason='supervised limit'
    while step<MAX and time.monotonic()<deadline:
        if history[-1]<=1.30:
            reason='comparison quality reached';break
        if step>=80 and (history[-81]-history[-1])/history[-81]<.001:
            reason='less than 0.1% score improvement over 80 provisional updates';break
        cm=ConstraintMap(m,pack['d0'],data.metric.sigma,raw)
        data.last_raw=raw
        G,J=data.derivative(p,pr,D)
        A=np.vstack((D*cm.raw_scale[:,None],G/data.metric.sigma[:,None],
            (pr.amplitude_gradient_N@D[m.d0_raw_indices])*cm.amplitude_scale))
        margins=cm.values(raw)
        margins[:535]=np.minimum(raw[:535],fraw)/m.raw_sigma[:535]-1e-8
        # Scored log barrier is part of the actual objective. Its contribution
        # to the first derivative is included in the linear model.
        standardized=G/(p[:,None]-1.e-8*data.metric.sigma[:,None])
        # Just the near-boundary terms need curvature as well as gradient.
        critical=(p/data.metric.sigma)<.01
        K=np.vstack((J,np.sqrt(MU)*standardized[critical]))
        rr=np.r_[r,np.full(critical.sum(),-np.sqrt(MU))]
        dx,active=direction(K,rr,A,margins,radius)
        old=merit(p,r)
        descent=-2*float(r@(J@dx)-MU*np.sum(standardized@dx))
        curvature=float((K@dx)@(K@dx))
        accepted=False
        for alpha in 2.**-np.arange(18):
            proposal=theta+alpha*dx
            trial,_=value(proposal)
            calls+=1
            constraints=cm.values(trial)
            if np.min(constraints)<=0:
                record(out,'reject',step=step,alpha=float(alpha),reason='active positivity',row=int(np.argmin(constraints)),margin=float(constraints.min()))
                continue
            pp,pr2,r2=data.model(trial)
            actual=old-merit(pp,r2)
            expected=alpha*descent-alpha**2*curvature
            if actual<=max(.005*expected,1e-11) or expected<=0 or r2@r2>=r@r:
                continue
            ff=fine_sidis(proposal)
            fm=cm.values(np.r_[ff,trial[535:]])
            if np.min(fm)<=0:
                record(out,'reject',step=step,alpha=float(alpha),reason='fine SIDIS positivity',row=int(np.argmin(fm)),margin=float(fm.min()))
                continue
            dv=alpha*dx
            D+=np.outer(trial-raw-D@dv,dv)/(dv@dv)
            theta,raw,fraw,p,pr,r=proposal,trial,ff,pp,pr2,r2
            step+=1
            radius=min(12.,max(.0001,radius*(1.6 if actual>.65*expected and alpha>=.5 else .75 if alpha<.5 else 1.)))
            history.append(float(r@r/764))
            snapshot(f'trial-{step:04}')
            record(out,'provisional',step=step,radius=radius,alpha=float(alpha),linear_constraints=len(active),
                   min_margin=float(np.min(fm)),**data.summarize(p,r))
            accepted=True
            break
        if not accepted and step==refresh:
            radius*=.25
            if radius<1e-6:
                reason='fresh local direction exhausted feasible descent';break
            continue
        if not accepted or step-refresh>=6:
            raw,D=value(theta,True)
            calls+=1
            refresh=step
    snapshot('endpoint')
    save(out/'result.json',dict(steps=step,reason=reason,parent=SOURCE,provisional=True,
          endpoint=sha(out/'endpoint.npz'),active_value_calls=calls,**data.summarize(p,r)))


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('out',type=Path)
    arg.add_argument('--worker',action='store_true')
    a=arg.parse_args()
    if a.worker:
        run(a.out)
    else:
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(a.out.name+'.json')
        spec=dict(owner='workstation-measured-joint-20261127',start=time.time(),deadline=time.time()+LIMITS['total_wall'],
                  commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),parent=SOURCE,
                  view='53305b10',family='23861a88',limits=LIMITS,max_updates=MAX,device=GPU,output=str(a.out),
                  admission='proposals only until whole-family and independent replay')
        save(claim,spec)
        assert json.loads(claim.read_text())==spec
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        sys.exit(local_supervisor.supervise(a.out,[sys.executable,__file__,str(a.out),'--worker'],limits=LIMITS))
