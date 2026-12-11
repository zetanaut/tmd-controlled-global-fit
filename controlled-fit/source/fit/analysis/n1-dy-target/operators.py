"""Grouped DY value and derivative transport over identical signed operator nodes."""
from collections import defaultdict

import numpy as np
import torch

from tmdlab import o02_evaluator as oracle


def gpu(a):
    return torch.as_tensor(a, device="cuda")


class Group:
    def __init__(self, coords, point, left, right, weights, fixed, rows):
        self.rows = np.array(rows)
        b, ib = np.unique(coords[:, 0], return_inverse=True)
        x, ix = np.unique(coords[:, 1:3].reshape(-1), return_inverse=True)
        ix = ix.reshape(-1, 2)
        self.b = gpu(b)
        self.x = gpu(np.repeat(x, 10))
        self.species = gpu(np.tile(np.arange(10), len(x)))
        # One exact (fraction, flavor, b) lookup per leg, with no coordinate rounding.
        self.left = gpu(((ix[point, 0]*10+left)*len(b)+ib[point]).astype(np.int32))
        self.right = gpu(((ix[point, 1]*10+right)*len(b)+ib[point]).astype(np.int32))
        self.kernel_index = gpu(ib[point].astype(np.int32))
        self.rapidity = gpu(2*np.log(coords[point,3]/3.))
        self.weights = gpu(np.asarray(weights))
        self.fixed = gpu(np.asarray(fixed))

    def values(self, net):
        if hasattr(net.incoming, "rate_knots_squared"):
            knots = net.incoming.rate_knots_squared
            rates = net.incoming._rates(self.x, self.species)
            # The analytic antiderivative of the same piecewise linear rate.
            areas = (.5*(rates[:,1:]+rates[:,:-1])*torch.diff(knots)).cumsum(1)
            prefix = torch.cat((torch.zeros_like(rates[:,:1]),areas),1)
            t = self.b.square()
            k = torch.searchsorted(knots,t,right=True)-1
            hi = (k+1).clamp(max=len(knots)-1)
            delta = t-knots[k]
            fraction = torch.where(hi>k, delta/(knots[hi]-knots[k]).clamp_min(1e-300),0.)
            table = -(prefix[:,k]+delta*((1-.5*fraction)*rates[:,k]+.5*fraction*rates[:,hi]))
        else:
            # Original N1 boundary, used only to check the independent target.
            tables = []
            for xs, ss in zip(self.x.split(64),self.species.split(64),strict=True):
                b,x,s = torch.broadcast_tensors(self.b[None,:],xs[:,None],ss[:,None])
                tables.append(net.incoming.log_multiplier(b,x,s))
            table = torch.cat(tables)
        flat = table.reshape(-1)
        logs = flat[self.left]+flat[self.right]+net.cs(self.b)[self.kernel_index]*self.rapidity
        return self.fixed+self.weights@torch.exp(logs)


def assemble(manifest, indices):
    entries = [manifest["entries"][i] for i in indices]
    groups = defaultdict(list)
    for j,e in enumerate(entries[:-8]):
        assert e["kind"]=="DY"
        from tmdlab.io import read
        meta=read(e["reference"]["path"])
        key=tuple(meta["array_manifest"][k]["sha256"] for k in ("coordinates","point_index","species1","species2"))
        groups[key].append((j,e))
    result=[]
    for members in groups.values():
        weights, fixed, rows = [], [], []
        for j,e in members:
            meta,a=oracle.load_dy(e["reference"])
            scale=e["unit_scale"]/meta["denominator"]/meta["density_volume"]
            weights.append(a["weights"]*scale)
            fixed.append(meta["fixed_numerator"]*scale)
            rows.append(j)
        result.append(Group(a["coordinates"],a["point_index"],a["species1"],a["species2"],weights,fixed,rows))
    d=manifest["D0_operator"]
    op=oracle.NumeratorOperator.load(d["path"])
    assert op.identity==d["identity"] and [e["operator_row_id"] for e in entries[-8:]]==op.metadata["row_ids"]
    a=op.arrays
    channels=a["weights_pb"].shape[1]
    n=len(a["coordinates"])
    left=np.tile([oracle.MAPPING[int(s)] for s in a["pid_a"]],n)
    right=np.tile([oracle.MAPPING[int(s)] for s in a["pid_b"]],n)
    weight=(a["radial"][:,:,None]*a["weights_pb"][None,:,:]).reshape(8,-1)
    result.append(Group(a["coordinates"],np.repeat(np.arange(n),channels),left,right,weight,
                        a["fixed_pb"].sum(axis=0),range(len(entries)-8,len(entries))))
    assert sorted(i for g in result for i in g.rows)==list(range(len(indices)))
    return result
