"""Unique fixed-target DY differences in the existing 19-role / 12-pair contract."""
import numpy as np


class FixedDifferences:
    def __init__(self,slots,rule_pairs,rows,pack):
        comparisons=[(name,'fine') for name in slots if name!='fine']+list(rule_pairs.values())
        seen=set()
        self.sources=[]
        for a,b in comparisons:
            for j,(ia,ib) in enumerate(zip(slots[a],slots[b],strict=True)):
                key=(j,min(ia,ib),max(ia,ib))
                if ia==ib or key in seen:
                    continue
                seen.add(key)
                self.sources.append((a,b,int(rows[j]),ia,ib))
        self.indices=np.array([r for _,_,r,_,_ in self.sources])
        self.left=np.array([j for _,_,_,j,_ in self.sources])
        self.right=np.array([j for _,_,_,_,j in self.sources])
        self.scale=1./pack['mapping'].raw_sigma[self.indices]
        self.fixed=np.array(pack['DY_fixed_error_raw'])[self.indices-535]*self.scale

    def differences(self,values):
        return (values[self.left]-values[self.right])*self.scale

    def jacobian(self,jac):
        return (jac[self.left]-jac[self.right])*self.scale[:,None]

    def verify(self,strip,point):
        wanted=np.array([point['role_'+a][i]-point['role_'+b][i] for a,b,i,_,_ in self.sources])*self.scale
        np.testing.assert_allclose(strip,wanted,atol=1e-7,rtol=0)
