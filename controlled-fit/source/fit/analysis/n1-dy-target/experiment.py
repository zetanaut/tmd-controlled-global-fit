"""Fit monotone incoming + NP CS to the 293 N1 DY predictions, with joint held-out replay."""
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
sys.path.insert(0,str(ROOT/"analysis/common-764"))
from compare import (CURRENT,FITS,GPU,HASHES,STAGE,bound,checked,experiment,family,
                     local_supervisor,m07_monotone_models,m07_streaming,m07j_runi_overlay,
                     models,projection,save,sha,transform)
from operators import assemble

BASE=STAGE/"20261124/common-764-a03"
REFERENCE={"N1":"c4ef5a103bc298b223241617939dd6fa25bc23a389c19ce5f9089c1fa6ea7b7f",
           "MC1":"25f0d617f84709cd1de1c2d01642721eb06c909da049b34cba68157e4b977826"}
LIMITS=dict(total_wall=10800,total_CPU=10800,stage_wall=10800,stage_CPU=10800,
            RSS_bytes=65*1024**3,event_bytes=512*1024**2)
TARGET=.1
MAX_UPDATES=1800
PARENT=STAGE/"20261124/n1-dy-target-a01"


def record(out, label, **fields):
    with (out/"events.jsonl").open("a") as f:
        f.write(json.dumps(dict(event=label,utc=time.time(),**fields),allow_nan=False)+"\n")
    print(label,fields,flush=True)


def describe_joint(pack, raw):
    metric,mapping=pack["metric"],pack["mapping"]
    pred,_=transform(raw,mapping,pack["d0"],require_positive=False)
    b=(metric.data-pred)/metric.sqrtD
    w=metric.W
    eta=np.linalg.solve(np.eye(w.shape[1])+w.T@w,w.T@b)
    pulls=b-w@eta
    q=float(pulls@pulls+eta@eta)
    mask=np.ones(len(raw),dtype=bool)
    mask[mapping.d0_raw_indices]=False
    bad=np.flatnonzero((raw<=0)|(mask&(raw/mapping.raw_sigma<=1e-8)))
    bad_pred=np.flatnonzero(pred/metric.sigma<=1e-8)
    if not len(bad) and not len(bad_pred):
        assert abs(metric.describe(pred,row_ids=mapping.scored_ids)["q"]-q)<1e-7
    return dict(signed_q_per_point=q/len(pred),raw_floor_failed=[mapping.raw_ids[i] for i in bad],
        negative_raw=int(np.sum(raw<=0)),negative_kaons=int(sum(raw[i]<=0 and "mults_k" in name for i,name in enumerate(mapping.raw_ids))),
        mapped_floor_failed=len(bad_pred),nuisance=float(eta@eta))


def fit(out):
    out.mkdir()
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")==GPU
    torch.cuda.set_per_process_memory_fraction(20*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    deadline=time.monotonic()+LIMITS["total_wall"]-60
    report=checked(CURRENT/"report.json")
    pack=m07j_runi_overlay.load(report["source_view"],report["family_acceptance"],family.load)
    mapping,metric=pack["mapping"],pack["metric"]
    ids=[i for i,s in enumerate(mapping.scored_ids) if "/DY." in s]
    raw_ids=np.asarray(mapping.scored_raw_indices)[ids]
    assert len(ids)==293 and np.array_equal(raw_ids[-8:],mapping.d0_raw_indices)
    groups=assemble(pack["manifest"],raw_ids)
    record(out,"operators",groups=len(groups),measurements=len(ids))
    nets={}
    reference={}
    for index,(name,module) in enumerate((("N1",models),("MC1",m07_monotone_models))):
        state=checked(FITS[name]/"final-state.json")
        path=bound(state["arrays"])
        assert sha(path)==HASHES[index*2]
        with np.load(path) as z:
            theta=z[state["value"]["theta"]["array"]]
        net=module.build().cuda()
        models.put(net,theta)
        nets[name]=net
        source=BASE/(name+"-active.npz")
        assert sha(source)==REFERENCE[name]
        with np.load(source) as z:
            reference[name]=z["prediction"][ids]
            original=z["raw"][raw_ids]
        raw=np.empty(293)
        with torch.no_grad():
            for g in groups:
                raw[g.rows]=g.values(net).cpu().numpy()
        err=float(np.max(np.abs((raw-original)/mapping.raw_sigma[raw_ids])))
        assert err<1e-7, (name,err)
        record(out,"reference_replay",name=name,max_raw_sigma=err)
    net=nets["MC1"]
    for p in net.outgoing.parameters():
        p.requires_grad_(False)
    params=[p for p in net.parameters() if p.requires_grad]
    train_mask=np.concatenate([np.full(p.numel(),p.requires_grad) for p in net.parameters()])
    initial=models.flat(net)
    target=reference["N1"]
    cov=metric.W[ids]@metric.W[ids].T+np.eye(len(ids))
    chol=np.linalg.cholesky(cov)
    sd=metric.sqrtD[ids]
    def whiten(v):
        return solve_triangular(chol,v/sd.reshape((-1,)+(1,)*(v.ndim-1)),lower=True)
    def model_at(x,derivative=False):
        theta=initial.copy()
        theta[train_mask]=x
        models.put(net,theta)
        raw=np.empty(293)
        jac=np.empty((293,len(x))) if derivative else None
        with torch.set_grad_enabled(derivative):
            for group in groups:
                y=group.values(net)
                raw[group.rows]=y.detach().cpu().numpy()
                if derivative:
                    for j,i in enumerate(group.rows):
                        grad=torch.autograd.grad(y[j],params,retain_graph=j+1<len(y))
                        jac[i]=torch.cat([p.reshape(-1) for p in grad]).cpu().numpy()
                del y
        if not np.isfinite(raw).all() or (raw<=0).any() or (raw[:-8]/mapping.raw_sigma[raw_ids[:-8]]<=1e-8).any():
            return None
        pr=pack["d0"].profile(raw[-8:],row_ids=pack["d0"].row_ids)
        if pr.status!="admissible":
            return None
        pred=raw.copy()
        pred[-8:]=pr.prediction
        if (pred/metric.sigma[ids]<=1e-8).any():
            return None
        if derivative:
            jac[-8:]=pr.prediction_jacobian_N@jac[-8:]
            jac=whiten(jac)
        return whiten(pred-target),jac,pred,raw
    previous=json.loads((PARENT/"result.json").read_text())
    parent_receipt=json.loads(PARENT.with_suffix(".supervisor.json").read_text())
    assert parent_receipt["exit_code"]==0 and parent_receipt["owned_worker_reaped"]
    parent_file=PARENT/f"dy-{previous['steps']:03}.npz"
    assert previous["reason"]=="diagnostic update bound" and sha(parent_file)==previous["theta_sha256"]
    with np.load(parent_file) as state:
        np.testing.assert_array_equal(state["theta"][~train_mask],initial[~train_mask])
        np.testing.assert_array_equal(state["target"],target)
        x=state["theta"][train_mask].copy()
        parent_pred=state["prediction"].copy()
    record(out,"resume",parent_steps=previous["steps"],sha256=sha(parent_file))
    def summary(pred,r):
        labels=[mapping.scored_ids[i] for i in ids]
        mask=np.array(["E288_400" in s for s in labels])
        cc=np.array([i for i,s in enumerate(labels) if "CDF_RunII" in s and s.split(":")[-1] in ("line21","line22")])
        assert len(cc)==2 and np.sum(mask)==78
        e=(pred[mask]-target[mask])/sd[mask]
        return dict(target_distance_per_point=float(r@r/293),
            data_chi2_per_point=float(np.linalg.norm(whiten(pred-metric.data[ids]))**2/293),
            e288_target_per_point=float(e@np.linalg.solve(cov[np.ix_(mask,mask)],e)/78),
            cdf_first_two=pred[cc].tolist())
    r,J,pred,raw=model_at(x,True)
    np.testing.assert_allclose((pred-parent_pred)/metric.sigma[ids],0,atol=1e-7)
    rng=np.random.default_rng(20261124)
    for _ in range(2):
        d=rng.normal(size=len(x)); d/=np.linalg.norm(d)
        eps=2e-5
        rp=model_at(x+eps*d)[0]; rm=model_at(x-eps*d)[0]
        fd=(rp-rm)/(2*eps)
        error=np.linalg.norm(fd-J@d)/max(1,np.linalg.norm(fd))
        assert error<2e-5,error
        record(out,"derivative_check",relative_error=float(error))
    def checkpoint(step):
        theta=initial.copy()
        theta[train_mask]=x
        np.savez(out/f"dy-{step:03}.npz",theta=theta,raw=raw,prediction=pred,target=target)
        record(out,"accepted" if step else "baseline",step=step,**summary(pred,r))
    checkpoint(0)
    radius=.5
    calls=5
    stop="diagnostic update bound"
    # Refreshed Gauss–Newton with secant corrections; check true signed values on every proposal.
    last_refresh=0
    n=0
    while n<MAX_UPDATES:
        if time.monotonic()>deadline-1200:
            stop="reserved joint replay time"; break
        if n and r@r/293 <= TARGET:
            stop="target comparison reached"; break
        gram=J@J.T
        eig,u=np.linalg.eigh(gram)
        eig=np.maximum(eig,0)
        rhs=u.T@r
        accepted=False
        for trial in range(12):
            damp=max(eig[-1]*1e-12,1e-12)
            while np.sum(eig*(rhs/(eig+damp))**2)>radius**2:
                damp*=2.
            dx=-J.T@(u@(rhs/(eig+damp)))
            candidate=model_at(x+dx)
            calls+=1
            predicted=(r@r)-(r+J@dx)@(r+J@dx)
            if candidate is not None and predicted>0:
                new_r,_,new_pred,new_raw=candidate
                ratio=(r@r-new_r@new_r)/predicted
                if ratio>.01:
                    J+=np.outer(new_r-r-J@dx,dx)/(dx@dx)
                    x=x+dx
                    r,pred,raw=new_r,new_pred,new_raw
                    radius=min(16.,radius*(1.7 if ratio>.65 else .85))
                    n+=1
                    checkpoint(n)
                    accepted=True
                    break
            radius*=.4
        if not accepted and n==last_refresh:
            stop="fresh Jacobian could not find a positive improving step"; break
        if not accepted or n-last_refresh>=4 or radius<1e-4:
            _,J,_,_=model_at(x,True)
            calls+=1
            last_refresh=n
            radius=max(.1,radius)
            record(out,"jacobian_refresh",step=n)
    theta=initial.copy()
    theta[train_mask]=x
    del groups,J,nets,net
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    record(out,"dy_finished",step=n,reason=stop,**summary(pred,r))
    joint={}
    for role in ("active","fine"):
        manifest=pack["manifests"][role]
        allraw=np.empty(828)
        blocks=[list(range(a,min(a+24,736))) for a in range(0,736,24)]
        blocks.extend(list(range(a,min(a+4,820))) for a in range(736,820,4))
        blocks.append(list(range(820,828)))
        from tmdlab.m07_monotone_chunked import MonotoneChunkEvaluator
        for block in blocks:
            ev=MonotoneChunkEvaluator(projection(manifest,block),m07_monotone_models.build(),
                device="cuda:0",profile="large",host_bytes=14*1024**3,deadline=deadline)
            val,_=ev.evaluate(theta,row_ids=ev.raw_ids,deadline=deadline)
            allraw[block]=val
            del ev
        np.save(out/(role+"-joint.npy"),allraw)
        if role=="active":
            error=float(np.max(np.abs((allraw[raw_ids]-raw)/mapping.raw_sigma[raw_ids])))
            assert error<1e-7,error
        joint[role]=describe_joint(pack,allraw)
        physical,_=transform(allraw,mapping,pack["d0"],require_positive=False)
        joint[role]["dy"]=summary(physical[ids],whiten(physical[ids]-target))
        record(out,"joint_replay",role=role,**joint[role])
    save(out/"result.json",dict(steps=n,reason=stop,charged_DY_states=calls,baseline=reference["MC1"].tolist(),
                                joint=joint,inherited_updates=previous["steps"],theta_sha256=sha(out/f"dy-{n:03}.npz"),seed="MC1-update78",
                                optimized_parameters=int(sum(train_mask)),fixed_outgoing=True))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--worker",action="store_true")
    a=parser.parse_args()
    if a.worker:
        fit(a.output)
    else:
        assert not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT)
        claim=Path.home()/".local/state/tmd-global-fit-lab/claims"/(a.output.name+".json")
        spec=dict(owner="n1-dy-target-local",started=time.time(),deadline=time.time()+LIMITS["total_wall"],
            commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            sources=HASHES[::2],target=REFERENCE,view="53305b10",family="23861a88",limits=LIMITS,
            device=GPU,GPU_bytes=20*1024**3,updates=MAX_UPDATES,output=str(a.output))
        save(claim,spec)
        assert json.loads(claim.read_text())==spec
        sys.exit(local_supervisor.supervise(a.output,[sys.executable,__file__,str(a.output),"--worker"],limits=LIMITS))
