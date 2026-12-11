"""Apply the MC2 sign-restoration procedure to one freshly initialized joint-width model."""
import numpy as np
from scipy.optimize import minimize
import torch

from fit import models, record
from nodes import Batch, assemble, evaluate, row


def restore(out, pack, net, seed):
    out.mkdir()
    sd=pack['mapping'].raw_sigma[:535]
    init=models.flat(net)
    np.save(out/'initial-theta.npy',init)
    groups={role:assemble(pack['manifests'][role],net) for role in ('active','fine')}
    def all_values(x):
        models.put(net,x)
        return {k:evaluate(v,net,535)[0] for k,v in groups.items()}
    x=init.copy()
    raws=all_values(x)
    np.savez(out/'initial-raw.npz',**raws)
    def info(raws):
        lo=np.minimum(raws['active'],raws['fine'])/sd
        return np.flatnonzero(lo<1.e-8),lo
    ids,lo=info(raws)
    selected=set(np.flatnonzero(lo<.012).tolist())
    record(out,'seed',seed=seed,failed=ids.tolist(),margin=float(lo.min()),restoration_rows=len(selected))
    for phase in range(10):
        if not len(ids):break
        # An analytic full-network derivative of the active and fine signed rows.
        sets=[]
        for role in groups:
            rr=pack['manifests'][role]['entries']
            bins={}
            for i in sorted(selected):
                value=row(rr[i]);bins.setdefault((len(value[2]),(len(value[0])-1).bit_length()),[]).append((i,value))
            sets.extend(Batch(rows[j:j+12],net) for rows in bins.values() for j in range(0,len(rows),12))
        scale=1.e4
        target=.0003
        best=[float('inf'),x]
        def fun(vec):
            models.put(net,vec)
            net.zero_grad(set_to_none=True)
            total=0.
            for g in sets:
                scores=g.values(net)/torch.from_numpy(sd[g.rows])
                residual=(scores-target).clamp(max=0)
                cost=.5*scale*(residual*residual).sum()
                cost.backward()
                total+=float(cost.detach())
            grad=np.concatenate([p.grad.numpy().reshape(-1) for p in net.parameters()])
            if total<best[0]:best[:]=[total,vec.copy()]
            return total,grad
        answer=minimize(fun,x,method='L-BFGS-B',jac=True,options=dict(maxiter=350,ftol=1e-16,gtol=1e-10,maxls=35))
        x=best[1]
        raws=all_values(x)
        ids,lo=info(raws)
        np.savez(out/f'phase-{phase:02}.npz',theta=x,**raws)
        record(out,'restoration',phase=phase,steps=int(answer.nit),cost=best[0],failed=ids.tolist(),min_margin=float(lo.min()))
        if len(ids) and set(ids).issubset(selected) and answer.nit<2:break
        selected.update(np.flatnonzero(lo<.001).tolist())
    return x
