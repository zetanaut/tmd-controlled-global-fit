"""Signed SIDIS positivity derivatives on every rule of any row near the existing floor."""
from collections import defaultdict
import numpy as np
import torch

from ds_collider_controls import ColliderControls
from nodes import Batch,evaluate,row


class ObservableControls(ColliderControls):
    def __init__(self,pack,bank,threshold=.035):
        super().__init__(pack,bank,threshold)
        self.pack=pack
        self.sigma=pack['mapping'].raw_sigma[:535]
        self.row_cache={}
        self.batches={}
        self.extra_sigma=np.empty(0)

    def near_zero(self,raws):
        return np.flatnonzero(np.min(np.stack([v[:535] for v in raws.values()]),axis=0)/self.sigma<.01)

    def start(self,raws):
        super().start(raws)
        self.pending_zero=set(self.near_zero(raws))
        self.zero=None

    def candidate(self,raws):
        super().candidate(raws)
        self.pending_zero.update(self.near_zero(raws))

    def needs_direction(self):
        return bool(np.any(self.pending & ~self.selected) or self.pending_zero.difference(self.zero or ()))

    def prepare(self,net):
        self.zero=frozenset(self.pending_zero)
        self.signed_sources=[]
        seen=set()
        for i in sorted(self.zero):
            for k,slots in self.bank.slots.items():
                uid=slots[i]
                if uid in seen:continue
                self.signed_sources.append((k,i,uid))
                seen.add(uid)
        key=tuple(v[2] for v in self.signed_sources)
        if key not in self.batches:
            grouped=defaultdict(list)
            for j,(k,i,uid) in enumerate(self.signed_sources):
                if uid not in self.row_cache:
                    self.row_cache[uid]=row(self.pack['manifests'][k]['entries'][i])
                r=self.row_cache[uid]
                grouped[(len(r[2]),len(r[0]).bit_length())].append((j,r))
            self.batches[key]=[Batch(entries[j:j+4],net) for entries in grouped.values()
                               for j in range(0,len(entries),4)]
        self.signed_eval=self.batches[key]
        self.extra_sigma=self.sigma[[v[1] for v in self.signed_sources]]

    def margins(self,net,raw,derivative,jac):
        margins,gradient=super().margins(net,raw,derivative,jac)
        if (jac and self.zero!=self.pending_zero) or not hasattr(self,'signed_eval'):
            self.prepare(net)
        if not len(self.extra_sigma):
            return margins,gradient
        pred,J=evaluate(self.signed_eval,net,len(self.extra_sigma),jac)
        full=np.r_[margins,pred/self.extra_sigma-1.e-8]
        return full,(np.vstack((gradient,J/self.extra_sigma[:,None])) if jac else None)

    def verify(self,checkpoint,actual):
        n=len(self.extra_sigma)
        if n:
            vals=[checkpoint['role_'+k][i] for k,i,_ in self.signed_sources]
            np.testing.assert_allclose(actual[-n:],vals/self.extra_sigma-1e-8,atol=1e-7,rtol=0)
        super().verify(checkpoint,actual[:-n] if n else actual)
