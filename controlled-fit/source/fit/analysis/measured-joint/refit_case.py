"""Pinned inputs and reference predictions for the independently initialized refits."""
import json
from pathlib import Path
import numpy as np
from fit import STAGE,sha

DAY=STAGE/'20261128'
OLD=STAGE/'20261127'
SOURCES={'MC1':('local-ref-MC1-l0-a01','3167ec124a3bcdfb8b999cd06f6af1cdf37f0cd6b0a0a4bdf0fdadb6be5f3d79'),
         'MC2':('local-ref-MC2-l0-a02','ac694ff681d56858375396c30bc2818c1e6cce7fd9b875cf0702b599307cb49e')}
WARM_HASH={('MC1',16):'595564bcd259b2f6a55137def896b4ee1d63828beff4f5422065fc1ed38b9588',
           ('MC1',64):'0597cb90faf17dd89f55f6b2ac2aaedbe5e9f9a64fe11601fa3cee28c3b88259',
           ('MC2',16):'3a04d4882588280f59e1469fbc322d2667795231ea9c4d5fea8820fed6f4ba6c',
           ('MC2',64):'43546b317d430f068ae78f4651ea2346a6d1344d9951f876890a4e03312a1602'}
def read(p):return json.loads(p.read_text())

class Case:
    def __init__(self,seed,length):
        self.seed,self.length=seed,length
        self.preflight=DAY/f'refit-seed-{seed}-a01'
        self.start=self.preflight/f'L{length}.npz'
        assert read(self.preflight.with_suffix('.supervisor.json'))['exit_code']==0
        admission=read(self.preflight/'result.json')[f'L{length}']
        assert admission['admitted'] and admission['point_sha']==sha(self.start) and admission['length']==length
        path,hash_value=SOURCES[seed]
        self.warm=OLD/path/'endpoint.npz'
        assert sha(self.warm)==hash_value
        self.warm_raw=OLD/f'local-tail-{seed}-matrix-a01'/f'raw-{length}.npz'
        assert sha(self.warm_raw)==WARM_HASH[seed,length]
        self.tag=f'refit-{seed}-L{length}'

    def verify_warm(self,state,scale,out):
        with np.load(self.warm) as z:v=state(z['theta'],allow_signed=True)
        with np.load(self.warm_raw) as z:
            active=float(np.max(np.abs((z['active']-v['raw'])*scale)))
            fine_sidis=float(np.max(np.abs((z['fine'][:535]-v['fine_sidis'])*scale[:535])))
        assert np.isfinite([active,fine_sidis]).all() and max(active,fine_sidis)<1e-7
        return dict(active_max_sigma=active,fine_SIDIS_max_sigma=fine_sidis,**v['stats'])
