"""Derivative of the eight-bin D0 Run II raw RMS with its common fine normalization."""
import math

import numpy as np
import torch
from numba import njit, prange

from ds_observable_controls import ObservableControls
from whole_guard import d0_terms, leg


@njit(parallel=True,cache=True)
def d0_pullback(offsets, pair, bindex, pid_a, pid_b, weights, radial_cotangent,
                logq, prefix, rates, lo, hi, dt, half, cs, widths):
    # Each rapidity context owns a disjoint accumulator; x values can recur across contexts.
    knots=rates.shape[1]
    grad=np.zeros((len(pair),2,10,knots))
    soft=np.zeros((len(pair),len(cs)))
    for c in prange(len(pair)):
        pref=np.zeros((2,10,knots))
        for i in range(offsets[c],offsets[c+1]):
            b=bindex[i]; k=lo[b]; h=hi[b]; t=dt[b]; f=half[b]
            w=radial_cotangent[i]
            if w==0.:continue
            for j in range(len(pid_a)):
                a,z=pid_a[j],pid_b[j]
                la=leg(prefix,rates,pair[c,0]*10+a,k,h,t,f)
                lz=leg(prefix,rates,pair[c,1]*10+z,k,h,t,f)
                term=w*weights[i,j]*math.exp(la+lz+logq[c]*cs[b])
                for side in range(2):
                    species=a if side==0 else z
                    pref[side,species,k]-=term
                    grad[c,side,species,k]-=term*t*(1-f)
                    grad[c,side,species,h]-=term*t*f
                soft[c,b]+=term*logq[c]
        for side in range(2):
            for species in range(10):
                acc=0.
                for k in range(knots-2,-1,-1):
                    acc+=pref[side,species,k+1]
                    gain=.5*widths[k]*acc
                    grad[c,side,species,k]+=gain
                    grad[c,side,species,k+1]+=gain
    merged=np.zeros_like(rates)
    for c in range(len(pair)):
        for side in range(2):
            j=pair[c,side]*10
            merged[j:j+10]+=grad[c,side]
    return merged,soft.sum(axis=0)


class Numerators:
    def __init__(self,group,net):
        self.g=group
        self.x,pair=np.unique(group.x,return_inverse=True)
        self.pair=pair.reshape(-1,2)
        self.offsets=np.r_[0,np.flatnonzero(np.diff(group.context))+1,len(group.context)]
        assert len(self.offsets)==len(self.pair)+1
        sk=net.incoming.rate_knots_squared.detach().cpu().numpy()
        t=group.b**2
        self.lo=np.searchsorted(sk,t,side='right')-1
        self.hi=np.minimum(self.lo+1,len(sk)-1)
        self.dt=t-sk[self.lo]
        self.half=.5*np.divide(self.dt,sk[self.hi]-sk[self.lo],out=np.zeros_like(t),where=self.hi!=self.lo)
        self.widths=np.diff(sk)
        self.logq=2*np.log(group.q/net.Qref)

    def forward(self,net,jac):
        dev=net.incoming.rate_knots_squared.device
        g=self.g
        tensor=lambda x:torch.as_tensor(x,device=dev)
        xs=tensor(np.repeat(self.x,10));sp=tensor(np.tile(np.arange(10),len(self.x)))
        with torch.set_grad_enabled(jac):
            self.rt=torch.cat([net.incoming._rates(x,s) for x,s in zip(xs.split(512),sp.split(512),strict=True)])
            self.ct=net.cs(tensor(g.b))
        rates=self.rt.detach().cpu().numpy()
        prefix=np.column_stack((np.zeros(len(rates)),np.cumsum(.5*(rates[:,1:]+rates[:,:-1])*self.widths,axis=1)))
        self.coefficients=(prefix,rates,self.lo,self.hi,self.dt,self.half,self.ct.detach().cpu().numpy())
        terms=d0_terms(g.weights,g.left,g.right,g.context,g.b_index,self.pair,self.logq,*self.coefficients)
        return g.fixed+g.radial@terms

    def pullback(self,cot,net):
        g=self.g
        radial=cot@g.radial
        gr,gc=d0_pullback(self.offsets,self.pair,g.b_index,g.left,g.right,g.weights,
                         radial,self.logq,*self.coefficients,self.widths)
        params=tuple(net.parameters())
        to=lambda x:torch.as_tensor(x,device=self.rt.device)
        gradients=torch.autograd.grad((self.rt,self.ct),params,(to(gr),to(gc)),allow_unused=True)
        return np.concatenate([np.zeros(p.numel()) if a is None else a.detach().cpu().numpy().ravel()
                               for p,a in zip(params,gradients,strict=True)])


class D0RMS:
    roles=('D0_QT64','fine')

    def __init__(self,pack,bank):
        self.block=pack['d0']
        self.fixed=np.asarray(pack['D0_fixed_error_pb'])
        self.rows=pack['mapping'].d0_raw_indices
        self.groups=[next(g for g in bank.collider if g.is_d0 and
                     np.array_equal(g.ids,bank.slots[k][self.rows])) for k in self.roles]
        self.operators=[]

    def scalar(self,a,b):
        block=self.block
        p=block.profile(b,row_ids=block.row_ids)
        assert p.status=='admissible'
        scale=1/(block.widths_GeV*block.sigma)
        en=(abs(a-b)+self.fixed)*scale
        norm=np.sqrt(np.mean(en**2))
        rms=norm*p.amplitude_per_pb
        da=(p.amplitude_per_pb/(len(b)*norm))*en*np.sign(a-b)*scale
        db=norm*p.amplitude_gradient_N-da
        return .02-rms,(-da,-db)

    def evaluate(self,net,jac):
        if not self.operators:self.operators=[Numerators(g,net) for g in self.groups]
        values=[op.forward(net,jac) for op in self.operators]
        margin,cot=self.scalar(*values)
        J=sum(op.pullback(c,net) for op,c in zip(self.operators,cot,strict=True)) if jac else None
        return margin,J


class RMSControls(ObservableControls):
    def __init__(self,pack,bank):
        super().__init__(pack,bank)
        self.d0rms=D0RMS(pack,bank)

    def margins(self,net,raw,derivative,jac):
        base,grad=super().margins(net,raw,derivative,jac)
        margin,J=self.d0rms.evaluate(net,jac)
        return np.r_[base,margin],np.vstack((grad,J)) if jac else None

    def verify(self,checkpoint,actual):
        d=self.d0rms
        expected,_=d.scalar(*(checkpoint['role_'+k][d.rows] for k in d.roles))
        np.testing.assert_allclose(actual[-1],expected,atol=1e-8,rtol=0)
        super().verify(checkpoint,actual[:-1])
