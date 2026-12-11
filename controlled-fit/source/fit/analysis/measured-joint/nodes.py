"""Signed SIDIS rows with live gradients on both legs and on the soft CS term."""
from collections import defaultdict

import numpy as np
import torch

from tmdlab import o02_evaluator as oracle


def row(entry):
    op = oracle.RowOperator.load(entry["path"])
    assert op.identity == entry["operator_identity"] and op.metadata["row"]["source_id"] == entry["source_id"]
    a = op.arrays
    c = a["coordinates"]
    assert np.all(c[:,1:]==c[0,1:])
    b, ib = np.unique(c[:,0],return_inverse=True)
    pairs, ip = np.unique(np.column_stack((a["incoming"],a["outgoing"])),axis=0,return_inverse=True)
    weight = np.zeros((len(pairs),len(b)))
    np.add.at(weight,(ip,ib),a["weights"])
    return b,c[0,1:],pairs,weight,a["fixed"][0]


def gpu(a):
    return torch.as_tensor(a,device="cuda")


class Batch:
    def __init__(self, rows, net):
        gpu=lambda a:torch.as_tensor(a,device=net.incoming.rate_knots_squared.device)
        self.rows=np.array([i for i,_ in rows])
        bs=[r[0] for _,r in rows]
        n=len(bs)
        nb=max(map(len,bs))
        ns=len(rows[0][1][2])
        b=np.zeros((n,1,nb))
        weights=np.zeros((n,ns,nb))
        for i,(_,r) in enumerate(rows):
            b[i,0,:len(r[0])]=r[0]
            weights[i,:,:len(r[0])]=r[3]
        self.weights=gpu(weights)
        self.b=gpu(b)
        xyz=np.stack([r[1] for _,r in rows])
        self.x=gpu(xyz[:,0].repeat(ns))
        self.z=gpu(xyz[:,1].repeat(ns))
        self.rapidity=gpu(2*np.log(xyz[:,2]/net.Qref)).reshape(n,1,1)
        pairs=np.concatenate([r[2] for _,r in rows])
        self.left=gpu(pairs[:,0].copy())
        self.right=gpu(pairs[:,1].copy())
        self.fixed=gpu(np.array([r[4] for _,r in rows]))
        t=self.b.square()
        knots=net.incoming.rate_knots_squared
        assert torch.equal(knots,net.outgoing.rate_knots_squared)
        lo=torch.searchsorted(knots,t.contiguous(),right=True)-1
        hi=(lo+1).clamp(max=len(knots)-1)
        self.dt=t-knots[lo]
        self.frac=torch.where(hi>lo,self.dt/torch.where(hi>lo,knots[hi]-knots[lo],1.),0.)
        self.lo=lo.expand(n,ns,nb)
        self.hi=hi.expand_as(self.lo)
        self.shape=(n,ns,-1)

    def logs(self, module, fraction, species):
        rate=module._rates(fraction,species).reshape(self.shape)
        areas=.5*(rate[:,:,1:]+rate[:,:,:-1])*torch.diff(module.rate_knots_squared)
        integral=torch.cat((torch.zeros_like(rate[:,:,:1]),areas.cumsum(-1)),-1)
        return -(integral.gather(2,self.lo) + self.dt*((1.-.5*self.frac)*rate.gather(2,self.lo)
                                                     +.5*self.frac*rate.gather(2,self.hi)))

    def values(self,net):
        logs=self.logs(net.incoming,self.x,self.left)+self.logs(net.outgoing,self.z,self.right)
        return self.fixed+(self.weights*(logs+self.rapidity*net.cs(self.b)).exp()).sum((1,2))


def assemble(manifest,net):
    bins=defaultdict(list)
    for i,e in enumerate(manifest["entries"][:535]):
        assert e["raw_index"]==i and e["kind"]=="SIDIS"
        r=row(e)
        bins[(len(r[2]),(len(r[0])-1).bit_length())].append((i,r))
    return [Batch(entries[j:j+12],net) for entries in bins.values() for j in range(0,len(entries),12)]


def evaluate(groups,net,n,jac=False):
    raw=np.empty(n)
    params=tuple(net.parameters())
    size=sum(p.numel() for p in params)
    D=np.zeros((n,size)) if jac else None
    with torch.set_grad_enabled(jac):
        for g in groups:
            y=g.values(net)
            raw[g.rows]=y.detach().cpu().numpy()
            if jac:
                for j,i in enumerate(g.rows):
                    gradients=torch.autograd.grad(y[j],params,retain_graph=j+1<len(y),allow_unused=True)
                    D[i]=torch.cat([(z if z is not None else torch.zeros_like(p)).reshape(-1)
                                    for z,p in zip(gradients,params,strict=True)]).cpu().numpy()
    assert np.isfinite(raw).all() and (D is None or np.isfinite(D).all())
    return raw,D
