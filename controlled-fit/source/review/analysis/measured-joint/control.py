"""CPU contraction of the whole quadrature family from authenticated signed coefficients."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from fit import (CURRENT,ROOT,STAGE,SOURCE,Data,bound,checked,family,local_supervisor,
    m07j_runi_overlay,m07_monotone_models,models,record,save,sha)
from tmdlab import o02_evaluator as oracle
from tmdlab.m07_accuracy import compare,compare_pairs
from tmdlab.m07_rescore import score_raw
from tmdlab.io import digest


def packet():
    r=checked(CURRENT/"report.json")
    return m07j_runi_overlay.load(r["source_view"],r["family_acceptance"],family.load)


def prepare(out):
    out.mkdir()
    p=packet()
    slots={}
    records={}
    groups=defaultdict(list)
    for role,man in p['manifests'].items():
        indices=[]
        for i,e in enumerate(man['entries']):
            assert e['raw_index']==i
            if e['kind']=='SIDIS':
                key=('SIDIS',e['operator_identity'])
            elif e['kind']=='DY':
                key=('DY',e['reference']['identity'],e['unit_scale'])
            else:
                key=('D0',man['D0_operator']['identity'],e['numerator_index'])
            if key not in records:
                records[key]=len(records)
                if e['kind']=='DY':
                    ref=e['reference']
                    assert sha(Path(ref['path']))==ref['json_sha256']
                    meta=json.loads(Path(ref['path']).read_text())
                    assert meta['identity']==ref['identity'] and meta['row']==ref['row']
                    group=tuple(meta['array_manifest'][j]['sha256'] for j in ('coordinates','point_index','species1','species2'))
                    groups[('DY',*group)].append((records[key],e))
                elif e['kind']=='SIDIS':
                    groups[('SIDIS',)].append((records[key],e))
                else:
                    groups[key[:2]].append((records[key],man['D0_operator'],e['numerator_index']))
            indices.append(records[key])
        slots[role]=indices
    inv=[]
    hashes={}
    def array(name,data):
        path=out/(name+'.npy')
        with path.open('xb') as f: np.save(f,data)
        hashes[path.name]=sha(path)
    for ig,(key,entries) in enumerate(groups.items()):
        stem=f'g{ig:03}'
        kind=key[0]
        ids=[e[0] for e in entries]
        if kind=='SIDIS':
            # Keep all signed channel terms, summed only for identical (b,in,out) in the same row.
            bnode=[];weight=[];sl=[];sr=[];x=[];z=[];Q=[];fixed=[];offset=[0];nchan=[]
            for _,e in entries:
                op=oracle.RowOperator.load(e['path'])
                assert op.identity==e['operator_identity'] and op.metadata['row']['source_id']==e['source_id']
                a=op.arrays;c=a['coordinates']
                assert np.all(c[:,1:]==c[0,1:])
                b,ib=np.unique(c[:,0],return_inverse=True)
                pairs,isp=np.unique(a['incoming']*30+a['outgoing'],return_inverse=True)
                w=np.bincount(isp*len(b)+ib,weights=a['weights'],minlength=len(pairs)*len(b)).reshape(len(pairs),len(b))
                x.append(c[0,1]);z.append(c[0,2]);Q.append(c[0,3]);fixed.append(a['fixed'][0])
                sl.extend(pairs//30);sr.extend(pairs%30);nchan.append(len(pairs))
                bnode.append(b);offset.append(offset[-1]+len(b));weight.append(w.ravel())
            for name,data in dict(b=np.concatenate(bnode),w=np.concatenate(weight),sl=sl,sr=sr,x=x,z=z,Q=Q,
                        fixed=fixed,offset=offset,nchan=nchan).items():array(stem+name,np.asarray(data))
        elif kind=='DY':
            fixed=[]
            for j,(_,e) in enumerate(entries):
                ref=e['reference'];path=Path(ref['path'])
                if j==0:
                    meta,a=oracle.load_dy(ref)
                    for field in ('coordinates','point_index','species1','species2'):
                        v=a[field]
                        if field=='point_index':v=v.astype(np.int32)
                        if field in ('species1','species2'):v=v.astype(np.int8)
                        array(stem+field,v)
                    w=a['weights']
                    del a
                else:
                    meta=json.loads(path.read_text())
                    path=path.with_suffix('.npz')
                    assert sha(path)==ref['npz_sha256']
                    with np.load(path) as f:w=f['weights']
                    assert oracle.historical_array_digest(w)==meta['array_manifest']['weights']['sha256']
                scale=e['unit_scale']/meta['denominator']/meta['density_volume']
                fixed.append(scale*meta['fixed_numerator'])
                array(stem+'w'+str(j),w*scale)
            array(stem+'fixed',np.asarray(fixed))
        else:
            op=oracle.NumeratorOperator.load(entries[0][1]['path'])
            assert op.identity==key[1] and [e[2] for e in entries]==list(range(8))
            for field,v in op.arrays.items():
                if field in ('coordinates','weights_pb','radial','pid_a','pid_b','fixed_pb'): array(stem+field,v)
        inv.append(dict(stem=stem,kind=kind,ids=ids))
        record(out,'prepared',kind=kind,group=ig,rows=len(ids))
    save(out/'index.json',dict(slots=slots,groups=inv,hashes=hashes,family=p['numerical_family_identity'],
                               raw_ids=list(p['mapping'].raw_ids)))


class Rate:
    def __init__(self,leg,x,sp):
        self.knots=leg.rate_knots_squared.numpy()
        xs=torch.from_numpy(np.array(x,dtype=np.float64))
        ss=torch.from_numpy(np.array(sp,dtype=np.int64))
        self.rate=np.concatenate([leg._rates(a,b).numpy() for a,b in zip(xs.split(64),ss.split(64),strict=True)])
        area=.5*(self.rate[:,1:]+self.rate[:,:-1])*np.diff(self.knots)
        self.pref=np.c_[np.zeros(len(xs)),np.cumsum(area,axis=1)]

    def radial(self,b):
        t=b*b
        k=np.searchsorted(self.knots,t,side='right')-1
        hi=np.minimum(k+1,len(self.knots)-1)
        dt=t-self.knots[k]
        f=np.divide(dt,self.knots[hi]-self.knots[k],out=np.zeros_like(dt),where=hi!=k)
        return k,hi,dt,f

    def logs(self,context,k,hi,dt,f):
        return -(self.pref[context,k]+dt*((1-.5*f)*self.rate[context,k]+.5*f*self.rate[context,hi]))


def field(stem,name):
    return np.load(str(stem)+name+'.npy',mmap_mode='r')


def sidis(stem,net):
    b,wt,sl,sr,x,z,q,fixed,offs,nc=[field(stem,k) for k in ('b','w','sl','sr','x','z','Q','fixed','offset','nchan')]
    left=Rate(net.incoming,np.repeat(x,nc),sl)
    right=Rate(net.outgoing,np.repeat(z,nc),sr)
    k,hi,dt,f=left.radial(b)
    ub,ib=np.unique(b,return_inverse=True)
    ker=net.cs(torch.from_numpy(ub)).numpy()
    res=np.array(fixed)
    channel=0; wi=0
    for i,(lo,end) in enumerate(zip(offs[:-1],offs[1:],strict=True)):
        part=slice(lo,end)
        ctx=np.arange(channel,channel+nc[i])[:,None]
        ix=(ctx,k[part],hi[part],dt[part],f[part])
        fac=np.exp(left.logs(*ix)+right.logs(*ix)+2*np.log(q[i]/net.Qref)*ker[ib[part]])
        res[i]+=wt[wi:wi+fac.size]@fac.ravel()
        channel+=nc[i];wi+=fac.size
    return res


def dy(stem,net,count,d0):
    c=field(stem,'coordinates')
    xs,ix=np.unique(c[:,1:3].reshape(-1),return_inverse=True);ix=ix.reshape(-1,2)
    table=Rate(net.incoming,np.repeat(xs,10),np.tile(np.arange(10),len(xs)))
    ub,ib=np.unique(c[:,0],return_inverse=True)
    k,hi,dt,f=table.radial(ub)
    ker=net.cs(torch.from_numpy(ub)).numpy()
    rapid=2*np.log(c[:,3]/net.Qref)
    if d0:
        w=field(stem,'weights_pb');radial=field(stem,'radial')
        la=np.array([oracle.MAPPING[int(s)] for s in field(stem,'pid_a')]);ra=np.array([oracle.MAPPING[int(s)] for s in field(stem,'pid_b')])
        result=np.array(field(stem,'fixed_pb').sum(0))
        for start in range(0,len(c),32768):
            ss=slice(start,start+32768);bb=ib[ss,None]
            B=(k[bb],hi[bb],dt[bb],f[bb])
            terms=np.exp(table.logs(ix[ss,0,None]*10+la,*B)+table.logs(ix[ss,1,None]*10+ra,*B)+ker[bb]*rapid[ss,None])
            result+=radial[:,ss]@(w[ss]*terms).sum(1)
        return result
    ip=field(stem,'point_index');left=field(stem,'species1');right=field(stem,'species2')
    terms=np.empty(len(ip))
    for start in range(0,len(ip),250000):
        ss=slice(start,start+250000)
        j=ip[ss];bb=ib[j]
        B=(k[bb],hi[bb],dt[bb],f[bb])
        terms[ss]=np.exp(table.logs(ix[j,0]*10+left[ss],*B)+table.logs(ix[j,1]*10+right[ss],*B)+rapid[j]*ker[bb])
    return np.array(field(stem,'fixed'))+np.array([field(stem,'w'+str(i))@terms for i in range(count)])


@torch.no_grad()
def replay(out,cache,points):
    out.mkdir()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    pack=packet(); m=pack['mapping']; data=Data(pack)
    idx=json.loads((cache/'index.json').read_text())
    assert idx['family']==pack['numerical_family_identity'] and idx['raw_ids']==list(m.raw_ids)
    # The catalog, including every source coefficient hash, is bound in the claim.
    for filename,h in idx['hashes'].items(): assert sha(cache/filename)==h
    model=m07_monotone_models.build()
    state=checked(CURRENT/'final-state.json');source=bound(state['arrays']);assert sha(source)==SOURCE
    with np.load(source) as z: parent=z[state['value']['theta']['array']]
    labels={'MC1':(parent,None)}
    for path in points:
        with np.load(path) as z:labels[path.stem]=(z['theta'],z['raw'])
    values={label:np.empty(max(max(v) for v in idx['slots'].values())+1) for label in labels}
    for group in idx['groups']:
        stem=cache/group['stem']; ids=group['ids']
        for label,(theta,_) in labels.items():
            models.put(model,theta)
            v=sidis(stem,model) if group['kind']=='SIDIS' else dy(stem,model,len(ids),group['kind']=='D0')
            values[label][ids]=v
        record(out,'group',id=group['stem'],rows=len(ids))
    process=np.array([e['kind'] for e in pack['manifest']['entries']])
    results={}
    for label,allraw in values.items():
        roles={r:allraw[indices] for r,indices in idx['slots'].items()}
        np.savez(out/(label+'-raw.npz'),**roles)
        if label=='MC1':
            for role,raw in roles.items():
                if role=='active':
                    ref=state
                else:ref=checked(CURRENT/('fit-u5-b0-numeric-'+role+'.json'))
                with np.load(bound(ref['arrays'])) as z:
                    np.testing.assert_array_equal(labels[label][0],z[ref['value']['theta']['array']])
                    np.testing.assert_allclose((raw-z[ref['value']['raw']['array']])*pack['raw_error_scale'],0.,atol=1e-7)
        else:
            err=np.max(np.abs(roles['active']-labels[label][1])*pack['raw_error_scale'])
            assert err<1.e-7,(label,err)
        controls={k:v for k,v in roles.items() if k!='fine'}
        whole=compare(pack,roles['fine'],controls,process,process[m.scored_raw_indices])
        pairs=compare_pairs(pack,roles,pack['comparison_pairs'],process,process[m.scored_raw_indices])
        save(out/(label+'-matrix.json'),dict(whole=whole,pairs=pairs))
        scores={}
        for role in ('active','fine'):
            pred,_,r=data.model(roles[role])
            scores[role]=data.summarize(pred,r)
        rejected=[name for name,v in whole['controls'].items() if not v['passed']]
        failed_pairs=[name for name,v in pairs['pairs'].items() if not v['report']['numerical_controls_passed']]
        failed_positivity=[r for r in roles if score_raw(pack,roles[r])['status']!='admissible']
        stats=dict(whole=bool(whole['numerical_controls_passed']),pairs=bool(pairs['passed']),fine_positive=whole['fine_admissible'],
                   controls_failed=rejected,pairs_failed=failed_pairs,nonpositive_roles=failed_positivity,scores=scores)
        results[label]=stats
        record(out,'result',state=label,**stats)
    assert results['MC1']['whole'] and results['MC1']['pairs'] and results['MC1']['fine_positive']
    save(out/'result.json',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--points',nargs='*',type=Path,default=[])
    parser.add_argument('--worker',action='store_true')
    a=parser.parse_args()
    if a.worker:
        prepare(a.out) if a.action=='prepare' else replay(a.out,a.cache,a.points)
    else:
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        lim=dict(total_wall=10800,total_CPU=10800,stage_wall=10800,stage_CPU=10800,RSS_bytes=36*1024**3,
                 event_bytes=(64*1024**3 if a.action=='prepare' else 256*1024**2))
        spec=dict(owner='workstation-joint-CPU-controls-20261127',start=time.time(),deadline=time.time()+10800,limits=lim,
                  commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),family='23861a88',
                  action=a.action,points={str(p):sha(p) for p in a.points},cache=None if a.cache is None else sha(a.cache/'index.json'),
                  output=str(a.out))
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(a.out.name+'.json')
        save(claim,spec); assert json.loads(claim.read_text())==spec
        sys.exit(local_supervisor.supervise(a.out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=lim))
