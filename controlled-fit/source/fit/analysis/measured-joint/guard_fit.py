"""Joint least squares with the measured standard/fine differences in its step constraints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from fit import (ROOT,CURRENT,STAGE,MU,GPU,Data,checked,direction,dy_groups,evaluate,family,local_supervisor,
                 m07j_runi_overlay,m07_monotone_models,models,record,save,sha,sidis_groups)
from width_probe import BASE,ROWS,ROLES,assemble_controls
from tmdlab.pv17_feasibility_constraints import ConstraintMap
from tmdlab.m07_rescore import score_raw
from whole_guard import WholeGuard, check_candidate
from reference import TABLE_SHA

class FixedOperators:
    """Read-only quadrature tensors shared by same-family arms on one device."""
    def __init__(self, pack, net, cdf, full_fixed=False):
        self.family = pack['numerical_family_identity']
        self.knots = net.incoming.rate_knots_squared.detach().clone()
        self.qref = net.Qref
        self.cdf = cdf.copy()
        self.sidis = (sidis_groups(pack['manifest'],net),sidis_groups(pack['manifests']['fine'],net))
        self.dy = dy_groups(pack['manifest'],np.arange(535,828))
        ids = pack['mapping'].raw_ids
        self.fixed_target = np.array([i for i in range(535,820) if any(tag in ids[i] for tag in ('DY.E288_','DY.E605.'))])
        assert len(self.fixed_target)==203
        roles=tuple(pack['manifests']) if full_fixed else ROLES
        self.extra = assemble_controls(pack,self.fixed_target,roles=roles)
        self.fixed_differences=None
        if full_fixed:
            from ds_fixed_rules import FixedDifferences
            self.fixed_differences=FixedDifferences(self.extra[1],pack['comparison_pairs'],self.fixed_target,pack)
        self.cdf_controls = assemble_controls(pack,cdf,roles=('fine',)) if len(cdf) else None

    def validate(self,pack,net,cdf):
        assert self.family==pack['numerical_family_identity'] and self.qref==net.Qref
        assert torch.equal(self.knots,net.incoming.rate_knots_squared) and torch.equal(self.knots,net.outgoing.rate_knots_squared)
        np.testing.assert_array_equal(self.cdf,cdf)


def run(out,start,steps,reference_weight=None,tail_case=None,*,verified_bank=None,operator_cache=None,profile=None):
    out.mkdir();torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    gp=torch.cuda.get_device_properties(0)
    assert str(gp.uuid).lower().removeprefix('gpu-')==GPU
    torch.cuda.set_per_process_memory_fraction(21*1024**3/gp.total_memory)
    torch.use_deterministic_algorithms(True)
    rep=checked(CURRENT/'report.json');pck=m07j_runi_overlay.load(rep['source_view'],rep['family_acceptance'],family.load)
    admission=WholeGuard(pck) if verified_bank is None else verified_bank
    assert admission.pack["numerical_family_identity"]==pck["numerical_family_identity"]
    data=Data(pck);m=data.m
    net=m07_monotone_models.build()
    if tail_case is not None:
        from refit_tail import TailFloor
        net.incoming=TailFloor(net.incoming,tail_case.length) if profile is None else profile.boundary(net.incoming)
        save(out/'identity.json',dict(seed=tail_case.seed,length=tail_case.length,reference_weight=reference_weight or 0.,
             reference_sha256=TABLE_SHA if reference_weight is not None else None,
             initial_checkpoint=sha(start),warm_replay=sha(tail_case.warm_raw),parameters=sum(p.numel() for p in net.parameters())))
    net=net.cuda()
    with np.load(start) as z:
        x=z['theta'];saved=z['raw']
    other=[k for k in ROLES if k!='fine']
    cm=ConstraintMap(m,pck['d0'],data.metric.sigma,saved)
    use_cdf=reference_weight is not None or tail_case is not None
    if reference_weight is not None:
        from reference import Reference
        reference=Reference('cuda')
    cdf=np.array([],dtype=int)
    if use_cdf:
        # The differentiable CDF II screen precedes complete finite-rule acceptance.
        lines={22,23,24,30,31,32,33}
        cdf=np.array([i for i,raw_id in enumerate(m.raw_ids)
                      if 'DY.CDF_RunII.' in raw_id and (tail_case is not None or int(raw_id.rsplit('line',1)[1]) in lines)])
        assert len(cdf)==(37 if tail_case is not None else len(lines))
    if operator_cache is None:
        operator_cache={}
    if 'fixed' not in operator_cache:
        operator_cache['fixed']=FixedOperators(pck,net,cdf,getattr(profile,'full_fixed',False))
    ops=operator_cache['fixed']
    ops.validate(pck,net,cdf)
    std,fine=ops.sidis
    dy=ops.dy
    extra,slots,n=ops.extra
    all_fixed=ops.fixed_differences
    fixed_target=ops.fixed_target
    sc=1/m.raw_sigma[fixed_target]
    fixed=np.asarray(pck['DY_fixed_error_raw'])[fixed_target-535]*sc
    if use_cdf:
        cdf_modules,cdf_slots,cdf_count=ops.cdf_controls
        cdf_scale=1./m.raw_sigma[cdf]
        cdf_limit=.05-np.asarray(pck['DY_fixed_error_raw'])[cdf-535]*cdf_scale

    extra_fit_controls=None
    if profile is not None and hasattr(profile,'extra_controls'):
        if 'profile_controls' not in operator_cache:
            operator_cache['profile_controls']=profile.extra_controls(pck,admission)
        extra_fit_controls=operator_cache['profile_controls']
        if hasattr(extra_fit_controls,'start'):
            with np.load(profile.warm_raw) as source:
                extra_fit_controls.start({k:source['role_'+k] for k in admission.slots})
            profile.collider=extra_fit_controls
            admission.candidate_observer=extra_fit_controls

    def state(x,jac=False,allow_signed=False):
        models.put(net,x)
        s,S=evaluate(std,net,535,jac);d,D=evaluate(dy,net,293,jac)
        raw=np.r_[s,d]
        if np.min(cm.raw_margins(raw))<=0 and not jac and not allow_signed:
            return None
        fs,FS=evaluate(fine,net,535,jac)
        if np.min(fs/m.raw_sigma[:535])<=1e-8 and not jac and not allow_signed:
            return None
        v,V=evaluate(extra,net,n,jac)
        pred,pr,r=data.model(raw);data.last_raw=raw
        scale=m.raw_sigma[:535]
        if all_fixed is None:
            dr=np.concatenate([(v[slots[k]]-v[slots['fine']])*sc for k in other])
            fixed_envelope=np.tile(fixed,len(other))
        else:
            dr=all_fixed.differences(v)
            fixed_envelope=all_fixed.fixed
        lim=.05-fixed_envelope
        q=cm.values(raw)
        fine_raw=np.r_[fs,d];fp,fpr,_=data.model(fine_raw)
        sids=m.scored_raw_indices<535
        sid_raw=(s-fs)/scale
        sid_pred=(pred[sids]-fp[sids])/data.metric.sigma[sids]
        margin=np.r_[q,fs/scale-1e-8,lim+dr,lim-dr,.05+sid_raw,.05-sid_raw,.05+sid_pred,.05-sid_pred]
        if use_cdf:
            cf,CF=evaluate(cdf_modules,net,cdf_count,jac)
            cdf_diff=(d[cdf-535]-cf[cdf_slots['fine']])*cdf_scale
            margin=np.r_[margin,cdf_limit+cdf_diff,cdf_limit-cdf_diff]
        if reference_weight is not None:
            ref_r,ref_J=reference.evaluate(net,1.,jac and reference_weight>0)
        b=pred-1e-8*data.metric.sigma
        obj=float(r@r-2*MU*np.log(b/data.metric.sigma).sum()) if np.all(b>0) else float('inf')
        stats=dict(joint=float(r@r/764),DY_control=float(np.max(abs(dr)+fixed_envelope)),
                   SIDIS_raw_control=float(np.max(abs(sid_raw))),SIDIS_scored_control=float(np.max(abs(sid_pred))))
        if use_cdf:stats['CDF_envelope']=float(np.max(.05-cdf_limit+abs(cdf_diff)))
        if reference_weight is not None:
            stats.update(reference=float(ref_r@ref_r/764),weight=reference_weight,
                         CDF_envelope=float(np.max(.05-cdf_limit+abs(cdf_diff))))
            stats['data_plus_reference']=stats['joint']+reference_weight*stats['reference']
            if reference_weight>0:
                obj+=reference_weight*(ref_r@ref_r)
                r=np.r_[r,np.sqrt(reference_weight)*ref_r]
        outp=dict(raw=raw,prediction=pred,fine_sidis=fs,stats=stats,resid=r,margin=margin,obj=obj)
        if jac:
            rawJ=np.vstack((S,D));G,J=data.derivative(pred,pr,rawJ)
            data.last_raw=fine_raw
            FG,_=data.derivative(fp,fpr,np.vstack((FS,D)))
            dq=np.vstack((rawJ*cm.raw_scale[:,None],G/data.metric.sigma[:,None],
                          (pr.amplitude_gradient_N@rawJ[m.d0_raw_indices])*cm.amplitude_scale))
            dd=(all_fixed.jacobian(V) if all_fixed is not None else
                np.vstack([(V[slots[k]]-V[slots['fine']])*sc[:,None] for k in other]))
            sr=(S-FS)/scale[:,None];sp=(G[sids]-FG[sids])/data.metric.sigma[sids,None]
            outp.update(A=np.vstack((dq,FS/scale[:,None],dd,-dd,sr,-sr,sp,-sp)),J=J,bar=G/b[:,None])
            if use_cdf:
                cd=(D[cdf-535]-CF[cdf_slots['fine']])*cdf_scale[:,None]
                outp['A']=np.vstack((outp['A'],cd,-cd))
                if reference_weight is not None and reference_weight>0:
                    outp['J']=np.vstack((J,np.sqrt(reference_weight)*ref_J))
        if all_fixed is not None:
            outp['fixed_differences']=dr
            outp['fixed_layout']=all_fixed
        if extra_fit_controls is not None:
            extra_margin,extra_J=extra_fit_controls.margins(net,raw,D,jac)
            outp['margin']=np.r_[outp['margin'],extra_margin]
            if jac:
                outp['A']=np.vstack((outp['A'],extra_J))
        return outp
    def snapshot(name,v):
        np.savez(out/(name+'.npz'),theta=x,raw=v['raw'],prediction=v['prediction'],fine_sidis=v['fine_sidis'])
    if profile is not None:
        return profile.relax(out,x,state,net,admission,data,steps)
    if tail_case is not None:
        record(out,'fixed-weight-GPU-replay',**tail_case.verify_warm(state,pck['raw_error_scale'],out))
    v=state(x,True)
    np.testing.assert_allclose((saved-v['raw'])*pck['raw_error_scale'],0.,atol=1e-7)
    assert score_raw(pck,v['raw'])['status']=='admissible'
    if not check_candidate(admission,net,x,v['raw'],out,'source'):
        save(out/'result.json',dict(accepted=0,tested=0,reason='starting checkpoint failed whole-fit numerical admission',parent=sha(start)))
        return
    for seed in (41401,41402):
        vec=np.random.default_rng(seed).normal(size=len(x));vec/=np.linalg.norm(vec)
        for eps in (1.e-5,2.e-5):
            plus=state(x+eps*vec,allow_signed=True);minus=state(x-eps*vec,allow_signed=True)
            assert plus is not None and minus is not None
            dmargin=(plus['margin']-minus['margin'])/(2*eps);dres=(plus['resid']-minus['resid'])/(2*eps)
            err=max(np.linalg.norm(v['A']@vec-dmargin)/max(1,np.linalg.norm(dmargin)),
                    np.linalg.norm(v['J']@vec-dres)/max(1,np.linalg.norm(dres)))
            record(out,'direction',seed=seed,eps=eps,error=float(err))
            assert err<2e-6
    record(out,'source',**v['stats']);snapshot('source',v)
    # Restore the existing integration inequalities while minimizing changes in measured residuals.
    # The interior buffer affects only restoration. Independent admission always uses the original limits.
    first_numeric=len(cm.labels)+535
    for iteration in range(24):
        if v['margin'].min()>=0:break
        close=np.where(v['margin'][first_numeric:]<.002)[0]+first_numeric
        assert len(close)>0
        distances=v['margin'][close]-.002
        objective=float(distances@distances)
        trace_scale=max(1.,np.linalg.norm(v['J'][:764],ord='fro')/max(np.linalg.norm(v['A'][close],ord='fro'),1e-12))
        K=np.vstack((v['A'][close],.05*v['J'][:764]/trace_scale))
        rr=np.r_[distances,np.zeros(764)]
        dx,active=direction(K,rr,v['A'],v['margin'],2.)
        for alpha in 2.**-np.arange(20):
            proposal=x+alpha*dx;z=state(proposal)
            if z is None or z['margin'][:first_numeric].min()<=0: continue
            remain=np.minimum(z['margin'][first_numeric:]-.002,0.)
            if remain@remain>=objective*(1.-1.e-5*alpha):continue
            if not check_candidate(admission,net,proposal,z['raw'],out,'restoration',iteration=iteration+1):continue
            x=proposal;v=state(x,True)
            record(out,'restoration',iteration=iteration+1,alpha=float(alpha),deviation=float(np.sqrt(remain@remain)),**v['stats'])
            snapshot(f'restored-{iteration+1:03}',v)
            break
        else:break
    if v['margin'].min()<0:
        snapshot('endpoint',v)
        save(out/'result.json',dict(accepted=0,restored=False,reason='whole fixed-target restoration unresolved',
                                    endpoint=sha(out/'endpoint.npz'),parent=sha(start),**v['stats']))
        return
    record(out,'start',**v['stats']);snapshot('initial',v)
    radius=.6;refresh=0;accepted=0;reason='bounded cell complete';deadline=time.monotonic()+10800
    crossing=None
    proposals=0
    while accepted<steps and time.monotonic()<deadline:
        if tail_case is not None and crossing is None and v['stats']['joint']<=1.50:
            crossing=accepted;snapshot('comparison',v)
            record(out,'comparison',step=accepted,proposals=proposals,**v['stats'])
        if tail_case is not None and crossing is not None and accepted>=crossing+100:
            reason='100 further updates after comparison crossing';break
        if tail_case is None and reference_weight is None and v['stats']['joint']<=1.50:
            reason='comparison score reached with the complete fixed-target guard';break
        J,r,A,B=v['J'],v['resid'],v['A'],v['bar']
        crit=v['prediction']/data.metric.sigma<.01
        K=np.vstack((J,np.sqrt(MU)*B[crit]));rr=np.r_[r,np.full(crit.sum(),-np.sqrt(MU))]
        dx,active=direction(K,rr,A,v['margin'],radius)
        descent=-2*float(r@(J@dx)-MU*np.sum(B@dx));curvature=float(np.linalg.norm(K@dx)**2)
        found=False
        for alpha in 2.**-np.arange(15):
            t=x+alpha*dx;z=state(t)
            proposals+=1
            if tail_case is not None:
                record(out,'line-evaluation',trial=proposals,before_step=accepted,alpha=float(alpha),
                       positive=z is not None, joint=z['stats']['joint'] if z is not None else None,
                       minimum_guard=float(z['margin'].min()) if z is not None else None)
            if z is None:continue
            expected=alpha*descent-alpha*alpha*curvature;gain=v['obj']-z['obj']
            if z['margin'].min()<0 or expected<=0 or gain<=max(.005*expected,1.e-11) or ((reference_weight is None or (tail_case is not None and reference_weight==0)) and z['stats']['joint']>=v['stats']['joint']):continue
            delta=t-x;norm=float(delta@delta)
            if norm<=1e-30:break
            if not check_candidate(admission,net,t,z['raw'],out,'proposal',trial=proposals,before_step=accepted):continue
            z['A']=A+np.outer(z['margin']-v['margin']-A@delta,delta)/norm
            z['J']=J+np.outer(z['resid']-r-J@delta,delta)/norm
            # Update the score-barrier Jacobian from the exact log-prediction secant.
            logs=np.log((z['prediction']-1e-8*data.metric.sigma)/(v['prediction']-1e-8*data.metric.sigma))
            z['bar']=B+np.outer(logs-B@delta,delta)/norm
            x,v=t,z;accepted+=1;found=True
            radius=min(6.,max(.0001,radius*(1.6 if gain>.65*expected and alpha>=.5 else .75 if alpha<.5 else 1.)))
            snapshot(f'trial-{accepted:04}',v)
            record(out,'proposal',step=accepted,alpha=float(alpha),radius=radius,constraints=len(active),**v['stats'])
            break
        if not found and accepted==refresh:
            radius*=.25
            if radius<1.e-6:
                reason='fresh constrained descent exhausted';break
        elif not found or accepted-refresh>=5:
            v=state(x,True);refresh=accepted
    snapshot('endpoint',v)
    save(out/'result.json',dict(accepted=accepted,tested=proposals,comparison_update=crossing,parent=sha(start),reason=reason,endpoint=sha(out/'endpoint.npz'),**v['stats']))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('start',type=Path);ap.add_argument('--steps',type=int,default=400)
    ap.add_argument('--reference-weight',type=float,choices=(0.,1.),default=None)
    ap.add_argument('--worker',action='store_true');a=ap.parse_args()
    if a.worker:run(a.out,a.start,a.steps,a.reference_weight)
    else:
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        limits=dict(total_wall=12600,stage_wall=12600,total_CPU=12600,stage_CPU=12600,RSS_bytes=80*1024**3,event_bytes=512*1024**2)
        spec=dict(owner='workstation-measured-guard-20261127',start=time.time(),deadline=time.time()+12600,limits=limits,
                  commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  parent=sha(a.start),steps=a.steps,output=str(a.out),device=GPU,admission='full separate family and intrinsic')
        if a.reference_weight is not None:
            from reference import PARENTS,TABLE_SHA
            assert a.steps==10
            if spec['parent'] not in PARENTS.values():
                stage=STAGE/'20261127'
                review=json.loads((stage/'local-ref-MC2-ancestor-matrix-a01/result.json').read_text())
                selected=next((key for key in ('trial-0215','trial-0210') if review[key]['whole'] and
                               review[key]['pairs'] and review[key]['fine_positive'] and not review[key]['nonpositive_roles']),None)
                assert selected and a.start==stage/'measured-MC2-fixed-target-a01'/(selected+'.npz')
                screen=json.loads((stage/'local-ref-MC2-CDF-ancestor-a01/result.json').read_text())['checks'][selected]
                assert screen['cdf_below_005'] and spec['parent']==screen['sha']
                spec.update(common_MC2_parent=selected,prior_unadmitted='local-ref-MC2-l1-a01')
            spec.update(reference=TABLE_SHA,reference_weight=a.reference_weight,
                        guards='203 fixed target and 7 impaired CDF II raw differences; complete external review')
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(a.out.name+'.json')
        save(claim,spec);assert json.loads(claim.read_text())==spec
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        sys.exit(local_supervisor.supervise(a.out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits))
