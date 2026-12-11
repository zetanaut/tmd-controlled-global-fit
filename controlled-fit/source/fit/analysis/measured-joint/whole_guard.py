"""Exact finite-rule admission before committing a joint-fit parameter update."""
from copy import deepcopy
import json
import math
from time import monotonic

import numpy as np
import torch
from numba import config, njit, prange, set_num_threads

from control import field, sidis
from fit import STAGE, models, record, sha
from tmdlab import o02_evaluator as oracle
from tmdlab.m07_accuracy import compare, compare_pairs
from tmdlab.m07_rescore import score_raw

BANK = STAGE / '20261127/measured-joint-controls-a01'
CATALOG = '899e41e0527e50cc5854be482327599796811e400bfd9830ed77e79c5d30c0c2'


@njit(inline='always')
def leg(prefix, rates, species_context, k, hi, dt, half):
    return -(prefix[species_context,k] + dt * (
        (1.0-half)*rates[species_context,k] + half*rates[species_context,hi]))


@njit(parallel=True)
def dy_terms(point, left, right, context, b_index, x_pair, log_rapidity,
             prefix, rates, lo, hi, dt, half, cs):
    out = np.empty(len(point))
    for i in prange(len(point)):
        row = point[i]
        c, b = context[row], b_index[row]
        k, h, t, f = lo[b], hi[b], dt[b], half[b]
        a = leg(prefix,rates,x_pair[c,0]*10+left[i],k,h,t,f)
        z = leg(prefix,rates,x_pair[c,1]*10+right[i],k,h,t,f)
        out[i] = math.exp(a+z+log_rapidity[c]*cs[b])
    return out


@njit(parallel=True)
def d0_terms(weights, left, right, context, b_index, x_pair, log_rapidity,
             prefix, rates, lo, hi, dt, half, cs):
    out = np.empty(len(context))
    for row in prange(len(context)):
        c, b = context[row], b_index[row]
        k, h, t, f = lo[b], hi[b], dt[b], half[b]
        kernel = log_rapidity[c]*cs[b]
        total = 0.
        for j in range(len(left)):
            a = leg(prefix,rates,x_pair[c,0]*10+left[j],k,h,t,f)
            z = leg(prefix,rates,x_pair[c,1]*10+right[j],k,h,t,f)
            total += weights[row,j]*math.exp(a+z+kernel)
        out[row] = total
    return out


class ColliderIntegral:
    """Keep exact node IDs and signed row weights in host memory across calls."""
    def __init__(self, stem, group):
        self.ids = group['ids']
        c = field(stem,'coordinates')
        changed = np.ones(len(c),dtype=bool)
        changed[1:] = ((c[1:,1]!=c[:-1,1]) | (c[1:,2]!=c[:-1,2]) | (c[1:,3]!=c[:-1,3]))
        self.context = np.cumsum(changed,dtype=np.int32)-1
        self.x = c[changed,1:3]
        self.q = c[changed,3]
        self.b, bi = np.unique(c[:,0],return_inverse=True)
        self.b_index = bi.astype(np.int32)
        self.is_d0 = group['kind']=='D0'
        if self.is_d0:
            self.weights = field(stem,'weights_pb')
            self.radial = field(stem,'radial')
            self.fixed = field(stem,'fixed_pb').sum(axis=0)
            self.left,self.right = [np.array([oracle.MAPPING[int(s)] for s in field(stem,key)])
                                    for key in ('pid_a','pid_b')]
        else:
            self.point = field(stem,'point_index')
            self.left,self.right = (field(stem,n) for n in ('species1','species2'))
            self.weights = [field(stem,'w'+str(j)) for j in range(len(self.ids))]
            self.fixed = field(stem,'fixed')

    def bind(self, fractions, radial):
        self.x_pair = np.searchsorted(fractions,self.x).astype(np.int32)
        self.b_subset = np.searchsorted(radial,self.b)

    def values(self, tables):
        prefix,rates,lo,hi,dt,half,cs,qref = tables
        b = self.b_subset
        args = (self.left,self.right,self.context,self.b_index,self.x_pair,2*np.log(self.q/qref),
                prefix,rates,lo[b],hi[b],dt[b],half[b],cs[b])
        if self.is_d0:
            terms = d0_terms(self.weights,*args)
            result = self.radial @ terms
        else:
            terms = dy_terms(self.point,*args)
            result = [w @ terms for w in self.weights]
        return self.fixed+result


class WholeGuard:
    def __init__(self, pack, bank=BANK):
        if sha(bank/'index.json') != CATALOG:
            raise ValueError('whole-fit coefficient catalog identity')
        idx = json.loads((bank/'index.json').read_text())
        if idx['family']!=pack['numerical_family_identity'] or idx['raw_ids']!=list(pack['mapping'].raw_ids):
            raise ValueError('whole-fit family or raw-row identity')
        for name,pin in idx['hashes'].items():
            if sha(bank/name)!=pin:
                raise ValueError('whole-fit coefficient identity: '+name)
        self.pack = pack
        self.slots = {role:np.asarray(rows) for role,rows in idx['slots'].items()}
        assert set(self.slots)==set(pack['manifests'])
        self.size = max(v.max() for v in self.slots.values())+1
        covered = sorted(i for g in idx['groups'] for i in g['ids'])
        assert covered == list(range(self.size))
        self.process = np.array([e['kind'] for e in pack['manifest']['entries']])
        self.scored = self.process[pack['mapping'].scored_raw_indices]
        self.sidis = [(bank/g['stem'],g['ids']) for g in idx['groups'] if g['kind']=='SIDIS']
        self.sidis_geometry = {}
        self.collider = [ColliderIntegral(bank/g['stem'],g) for g in idx['groups'] if g['kind']!='SIDIS']
        self.x = np.unique(np.concatenate([g.x.ravel() for g in self.collider]))
        self.b = np.unique(np.concatenate([g.b for g in self.collider]))
        for group in self.collider:
            group.bind(self.x,self.b)
        set_num_threads(min(8, config.NUMBA_NUM_THREADS))

    @torch.no_grad()
    def raw_rules(self, net):
        device = net.incoming.rate_knots_squared.device
        xs = torch.as_tensor(np.repeat(self.x,10),device=device)
        species = torch.as_tensor(np.tile(np.arange(10),len(self.x)),device=device)
        rates = np.concatenate([net.incoming._rates(a,b).cpu().numpy()
                                for a,b in zip(xs.split(512),species.split(512),strict=True)])
        knots = net.incoming.rate_knots_squared.cpu().numpy()
        areas = .5*(rates[:,1:]+rates[:,:-1])*np.diff(knots)
        prefix = np.column_stack((np.zeros(len(rates)),np.cumsum(areas,axis=1)))
        rad = self.b**2
        lo = np.searchsorted(knots,rad,side='right')-1
        hi = (lo+1).clip(max=len(knots)-1)
        dt = rad-knots[lo]
        half = .5*np.divide(dt,knots[hi]-knots[lo],out=np.zeros_like(dt),where=lo!=hi)
        cs = net.cs(torch.as_tensor(self.b,device=device)).cpu().numpy()
        tables = prefix,rates,lo,hi,dt,half,cs,net.Qref
        result = np.empty(self.size)
        host = deepcopy(net).cpu().eval() if device.type!='cpu' else net
        for stem,ids in self.sidis:
            from ds_sidis_guard import SignedSIDIS
            if stem not in self.sidis_geometry:
                self.sidis_geometry[stem]=SignedSIDIS(stem,host)
            result[ids]=self.sidis_geometry[stem].values(host)
        for group in self.collider:
            result[group.ids] = group.values(tables)
        return {role:result[indices] for role,indices in self.slots.items()}

    def verdict(self, raws):
        nonfinite = [k for k,v in raws.items() if not np.isfinite(v).all()]
        if nonfinite:
            return dict(admitted=False,nonfinite_roles=nonfinite)
        signs = {}
        for name,values in raws.items():
            result = score_raw(self.pack,values)
            if result['status']!='admissible':
                signs[name] = {k:result[k] for k in ('reason','nonpositive_raw_indices','raw_floor_failed_indices') if k in result}
        families = {k:v for k,v in raws.items() if k!='fine'}
        whole = compare(self.pack,raws['fine'],families,self.process,self.scored)
        pairs = compare_pairs(self.pack,raws,self.pack['comparison_pairs'],self.process,self.scored)
        failed = [k for k,v in whole['controls'].items() if not v['passed']]
        failed_pairs = [k for k,v in pairs['pairs'].items() if not v['report']['numerical_controls_passed']]
        return dict(admitted=bool(not signs and whole['numerical_controls_passed'] and pairs['passed']),
                    failed_rules=failed,failed_pairs=failed_pairs,positivity=signs)

    def check(self, net, active):
        start = monotonic()
        raws = self.raw_rules(net)
        if np.isfinite(raws['active']).all():
            err = np.max(np.abs((raws['active']-active)*self.pack['raw_error_scale']))
            if not np.isfinite(err) or err>=1.e-7:
                raise ValueError(f'active evaluator and whole-fit guard disagree: {err} sigma')
        if hasattr(self,'candidate_observer'):
            self.candidate_observer.candidate(raws)
        return dict(self.verdict(raws),seconds=monotonic()-start)


def check_candidate(guard, net, theta, active, out, stage, **fields):
    """The same pre-commit decision is used for source, restoration and line search."""
    models.put(net,theta)
    report = guard.check(net,active)
    record(out,'whole-rule-admission',stage=stage,**fields,**report)
    return report['admitted']
