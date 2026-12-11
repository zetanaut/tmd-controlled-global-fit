"""Fit-time derivatives of the Run I comparisons already enforced by the whole guard."""
import numpy as np
from nodes import evaluate
from width_probe import assemble_controls


class RunIControls:
    def __init__(self, pack, bank):
        self.rows=np.array([764,766,768])
        for i in self.rows:
            assert 'DY.CDF_RunI.list' in pack['mapping'].raw_ids[i]
        for a,b in [('active','DY_interior_coarse'),('DY_qT16','DY_Q16_radial_fine')]:
            np.testing.assert_array_equal(bank.slots[a][self.rows],bank.slots[b][self.rows])
        self.modules,self.slots,self.size=assemble_controls(pack,self.rows,roles=('fine','DY_Q16_radial_fine'))
        self.scale=1./pack['mapping'].raw_sigma[self.rows]
        self.limit=.05-np.array(pack['DY_fixed_error_raw'])[self.rows-535]*self.scale

    def margins(self,net,raw,derivative,jac):
        values,J=evaluate(self.modules,net,self.size,jac)
        q=self.slots['DY_Q16_radial_fine']
        f=self.slots['fine']
        diffs=np.r_[(values[q]-values[f])*self.scale,(raw[self.rows]-values[q])*self.scale]
        limits=np.tile(self.limit,2)
        result=np.r_[limits+diffs,limits-diffs]
        gradients=None
        if jac:
            signs=np.vstack(((J[q]-J[f])*self.scale[:,None],
                             (derivative[self.rows-535]-J[q])*self.scale[:,None]))
            gradients=np.vstack((signs,-signs))
        return result,gradients
