"""The exact incoming decay-rate floor qualified in the fixed-weight replay."""
import torch
from tmdlab import m07_monotone_models

class TailFloor(m07_monotone_models.Boundary):
    def __init__(self,base,length):
        super().__init__(base.cfg,outgoing=False,grid=base.grid)
        self.load_state_dict(base.state_dict())
        squared=self.rate_knots_squared
        start=squared[torch.searchsorted(squared,64.)]
        end=squared[torch.searchsorted(squared,256.)]
        window=((squared-start)/(end-start)).clamp(0.,1.)
        self.register_buffer('minimum_rate',window/length**2)

    def _rates(self,fraction,species):
        rates=super()._rates(fraction,species)
        light=(species>=2)&(species<=7)
        return torch.where(light[:,None],torch.maximum(rates,self.minimum_rate),rates)

