"""Evaluate the fixed signed SIDIS rules on their original nodes with cached geometry."""
import math
import numpy as np
import torch
from numba import njit,prange

from control import field,Rate


@njit(parallel=True,cache=True)
def contract(weights,offset,counts,start_channels,start_weights,left,right,low,dt,half,
             left_pre,left_rate,right_pre,right_rate,bslot,cs,rapidity,fixed):
    result=fixed.copy()
    last=left_rate.shape[1]-1
    for row in prange(len(counts)):
        total=0.
        lo=offset[row]
        n=offset[row+1]-lo
        for j in range(counts[row]):
            a=left[start_channels[row]+j]
            z=right[start_channels[row]+j]
            wi=start_weights[row]+j*n
            for begin in range(0,n,128):
                local=0.
                for t in range(begin,min(begin+128,n)):
                    p=lo+t
                    k=low[p]
                    h=min(k+1,last)
                    u=half[p]
                    incoming=left_pre[a,k]+dt[p]*((1.-u)*left_rate[a,k]+u*left_rate[a,h])
                    outgoing=right_pre[z,k]+dt[p]*((1.-u)*right_rate[z,k]+u*right_rate[z,h])
                    local+=weights[wi+t]*math.exp(-incoming-outgoing+rapidity[row]*cs[bslot[p]])
                total+=local
        result[row]+=total
    return result


def unique_contexts(fractions,counts,species):
    pairs,index=np.unique(np.column_stack((np.repeat(fractions,counts),species)),axis=0,return_inverse=True)
    return pairs[:,0].copy(),pairs[:,1].astype(np.int64),index.astype(np.int32)


class SignedSIDIS:
    def __init__(self,stem,net):
        self.knots=net.incoming.rate_knots_squared.detach().cpu().numpy().copy()
        np.testing.assert_array_equal(self.knots,net.outgoing.rate_knots_squared.detach().cpu().numpy())
        self.qref=net.Qref
        self.offset=field(stem,'offset')
        self.counts=field(stem,'nchan')
        self.start_channels=np.r_[0,self.counts.cumsum()[:-1]]
        self.start_weights=np.r_[0,(self.counts*np.diff(self.offset)).cumsum()[:-1]]
        self.x,self.lsp,self.left=unique_contexts(field(stem,'x'),self.counts,field(stem,'sl'))
        self.z,self.rsp,self.right=unique_contexts(field(stem,'z'),self.counts,field(stem,'sr'))
        self.rapidity=2*np.log(field(stem,'Q')/self.qref)
        self.fixed=field(stem,'fixed')
        self.weights=field(stem,'w')
        b=field(stem,'b')
        self.b,inv=np.unique(b,return_inverse=True)
        self.bslot=inv.astype(np.int32)
        del inv
        self.low=np.empty(len(b),dtype=np.int32)
        self.dt=np.empty(len(b))
        self.half=np.empty(len(b))
        for begin in range(0,len(b),1000000):
            sl=slice(begin,begin+1000000)
            t=b[sl]**2
            k=np.searchsorted(self.knots,t,side='right')-1
            h=np.minimum(k+1,len(self.knots)-1)
            self.low[sl]=k
            self.dt[sl]=t-self.knots[k]
            self.half[sl]=.5*np.divide(self.dt[sl],self.knots[h]-self.knots[k],
                                       out=np.zeros(len(t)),where=(k!=h))

    def values(self,net):
        np.testing.assert_array_equal(self.knots,net.incoming.rate_knots_squared.numpy())
        np.testing.assert_array_equal(self.knots,net.outgoing.rate_knots_squared.numpy())
        assert net.Qref==self.qref
        left=Rate(net.incoming,self.x,self.lsp)
        right=Rate(net.outgoing,self.z,self.rsp)
        cs=np.concatenate([net.cs(b).numpy() for b in torch.from_numpy(self.b).split(500000)])
        return contract(self.weights,self.offset,self.counts,self.start_channels,self.start_weights,
                        self.left,self.right,self.low,self.dt,self.half,left.pref,left.rate,
                        right.pref,right.rate,self.bslot,cs,self.rapidity,self.fixed)
