"""Differentiate near-boundary collider rule pairs with the authenticated host operators."""
import numpy as np
import torch
from numba import njit,prange

from ds_fixed_rules import FixedDifferences
from whole_guard import leg


@njit(parallel=True,cache=True)
def factors(a,z,b,rap,k,h,dt,half,prefix,rates,cs):
    result=np.empty(len(a))
    for j in prange(len(a)):
        i=b[j]
        v=leg(prefix,rates,a[j],k[i],h[i],dt[i],half[i])
        w=leg(prefix,rates,z[j],k[i],h[i],dt[i],half[i])
        result[j]=np.exp(v+w+rap[j]*cs[i])
    return result


@njit(cache=True)
def pullback(weights,terms,a,z,b,rap,k,h,dt,half,widths,n_context):
    knots=len(widths)+1
    prefix=np.zeros((n_context,knots))
    rates=np.zeros((n_context,knots))
    cs=np.zeros(len(k))
    for j in range(len(a)):
        i=b[j]
        l=k[i]
        u=h[i]
        weight=weights[j]*terms[j]
        for species in (a[j],z[j]):
            prefix[species,l]-=weight
            rates[species,l]-=weight*dt[i]*(1.-half[i])
            rates[species,u]-=weight*dt[i]*half[i]
        cs[i]+=weight*rap[j]
    for s in range(n_context):
        cumulative=0.
        for l in range(knots-2,-1,-1):
            cumulative+=prefix[s,l+1]
            gain=.5*widths[l]*cumulative
            rates[s,l]+=gain
            rates[s,l+1]+=gain
    return rates,cs


class HostGroup:
    def __init__(self,g,net):
        self.g=g
        self.x,pair=np.unique(g.x,return_inverse=True)
        pair=pair.reshape(-1,2)
        n=len(g.point)
        self.a,self.z,self.b=(np.empty(n,dtype=np.int32) for _ in range(3))
        self.rap=np.empty(n)
        for j in range(0,n,500000):
            s=slice(j,j+500000)
            point=g.point[s]
            ctx=g.context[point]
            self.a[s]=pair[ctx,0]*10+g.left[s]
            self.z[s]=pair[ctx,1]*10+g.right[s]
            self.b[s]=g.b_index[point]
            self.rap[s]=2*np.log(g.q[ctx]/net.Qref)
        knots=net.incoming.rate_knots_squared.detach().cpu().numpy()
        self.widths=np.diff(knots)
        t=g.b**2
        self.k=np.searchsorted(knots,t,side='right')-1
        self.h=np.minimum(self.k+1,len(knots)-1)
        self.dt=t-knots[self.k]
        self.half=.5*np.divide(self.dt,knots[self.h]-knots[self.k],out=np.zeros_like(t),
                                where=self.h!=self.k)
        self.fraction=np.repeat(self.x,10)
        self.species=np.tile(np.arange(10),len(self.x))

    def evaluate(self,net,ids,jac):
        device=net.incoming.rate_knots_squared.device
        to_tensor=lambda v:torch.as_tensor(v,device=device)
        with torch.set_grad_enabled(jac):
            x=to_tensor(self.fraction)
            s=to_tensor(self.species)
            rates=torch.cat([net.incoming._rates(f,sp) for f,sp in zip(x.split(512),s.split(512),strict=True)])
            cs=net.cs(to_tensor(self.g.b))
            r=rates.detach().cpu().numpy()
            pref=np.column_stack((np.zeros(len(r)),np.cumsum(.5*(r[:,1:]+r[:,:-1])*self.widths,axis=1)))
            terms=factors(self.a,self.z,self.b,self.rap,self.k,self.h,self.dt,self.half,
                          pref,r,cs.detach().cpu().numpy())
            values={}
            derivatives={}
            params=tuple(net.parameters())
            for j,pos in enumerate(ids):
                uid=self.g.ids[pos]
                w=self.g.weights[pos]
                values[uid]=float(self.g.fixed[pos]+w@terms)
                if jac:
                    gr,gcs=pullback(w,terms,self.a,self.z,self.b,self.rap,self.k,self.h,self.dt,
                                    self.half,self.widths,len(r))
                    grads=torch.autograd.grad((rates,cs),params,(to_tensor(gr),to_tensor(gcs)),
                                              retain_graph=(j+1<len(ids)),allow_unused=True)
                    derivatives[uid]=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                                                for g,p in zip(grads,params,strict=True)]).detach().cpu().numpy()
        return values,derivatives


class ColliderControls:
    def __init__(self,pack,bank,threshold=.035):
        self.bank=bank
        self.threshold=threshold
        rows=np.arange(738,820)
        slots={k:v[rows] for k,v in bank.slots.items()}
        self.layout=FixedDifferences(slots,pack['comparison_pairs'],rows,pack)
        self.mapping={uid:(j,i) for j,g in enumerate(bank.collider) if not g.is_d0
                      for i,uid in enumerate(g.ids)}
        self.groups={}
        self.selected=np.zeros(len(self.layout.left),dtype=bool)
        self.total=bank.size

    def near(self,raws):
        values=np.zeros(self.total)
        for a,idx in self.bank.slots.items():
            values[idx[738:820]]=raws[a][738:820]
        return abs(self.layout.differences(values))+self.layout.fixed>=self.threshold

    def start(self,raws):
        self.selected=self.near(raws)
        self.pending=self.selected.copy()

    def candidate(self,raws):
        self.pending |= self.near(raws)

    def margins(self,net,raw,derivative,jac):
        if jac:
            self.selected |= self.pending
        L=self.layout
        pick=self.selected
        if not np.any(pick):
            size=sum(p.numel() for p in net.parameters())
            return np.empty(0),(np.empty((0,size)) if jac else None)
        left,right=L.left[pick],L.right[pick]
        bygroup={}
        for uid in np.union1d(left,right):
            g,i=self.mapping[uid]
            bygroup.setdefault(g,[]).append(i)
        vals=np.zeros(self.total)
        gradients={}
        for g,indices in bygroup.items():
            if g not in self.groups:self.groups[g]=HostGroup(self.bank.collider[g],net)
            v,J=self.groups[g].evaluate(net,indices,jac)
            for uid,value in v.items():vals[uid]=value
            gradients.update(J)
        delta=(vals[left]-vals[right])*L.scale[pick]
        lim=.05-L.fixed[pick]
        margins=np.r_[lim+delta,lim-delta]
        gradient=None
        if jac:
            M=np.array([gradients[a]-gradients[b] for a,b in zip(left,right,strict=True)])*L.scale[pick,None]
            gradient=np.vstack((M,-M))
        return margins,gradient

    def verify(self,checkpoint,actual):
        L=self.layout
        if not self.selected.any():return
        targets=np.array([checkpoint['role_'+a][i]-checkpoint['role_'+b][i] for a,b,i,_,_ in L.sources])[self.selected]
        limit=.05-L.fixed[self.selected]
        delta=targets*L.scale[self.selected]
        wanted=np.r_[limit+delta,limit-delta]
        np.testing.assert_allclose(actual[-len(wanted):],wanted,atol=1e-7,rtol=0)
