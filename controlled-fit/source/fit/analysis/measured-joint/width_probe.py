"""Trace resolved DY control rows and scan the existing d/s width parameters."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from fit import (ROOT,CURRENT,STAGE,Data,GPU,bound,checked,dy_groups,evaluate,family,local_supervisor,
                 m07j_runi_overlay,m07_monotone_models,models,record,save,sha,sidis_groups)
from operators import Group
from tmdlab import o02_evaluator as oracle
from tmdlab.pv17_feasibility_constraints import ConstraintMap

BASE=STAGE/'20261127/measured-joint-a01'
REVIEW=STAGE/'20261127/measured-MC1-matrix-a01'
ROWS=np.array([535,618,620,628,658,663,665,666,669,673,674,678,713,722,723,734,735])
ROLES=('fine','DY_tail_coarse','DY_source_Q32','DY_interior_coarse','active')
def assemble_controls(pack,rows=ROWS,roles=ROLES):
    groups={}
    slots={}
    entries={}
    for role in roles:
        ids=[]
        for i in rows:
            e=pack['manifests'][role]['entries'][i]
            assert e['kind']=='DY'
            key=(e['reference']['identity'],e['unit_scale'])
            if key not in entries:entries[key]=(len(entries),e)
            ids.append(entries[key][0])
        slots[role]=ids
    for idx,e in entries.values():
        meta=json.loads(bound_ref(e).read_text())
        key=tuple(meta['array_manifest'][k]['sha256'] for k in ('coordinates','point_index','species1','species2'))
        groups.setdefault(key,[]).append((idx,e))
    modules=[]
    for g in groups.values():
        weights=[];fixed=[];ids=[]
        for i,e in g:
            meta,a=oracle.load_dy(e['reference'])
            sc=e['unit_scale']/meta['denominator']/meta['density_volume']
            weights.append(a['weights']*sc);fixed.append(meta['fixed_numerator']*sc);ids.append(i)
        modules.append(Group(a['coordinates'],a['point_index'],a['species1'],a['species2'],weights,fixed,ids))
    return modules,slots,len(entries)
def bound_ref(e):
    p=Path(e['reference']['path'])
    assert sha(p)==e['reference']['json_sha256']
    return p

def run(out):
    out.mkdir();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    gp=torch.cuda.get_device_properties(0)
    assert str(gp.uuid).lower().removeprefix('gpu-')==GPU
    torch.cuda.set_per_process_memory_fraction(21*1024**3/gp.total_memory)
    torch.use_deterministic_algorithms(True)
    r=checked(CURRENT/'report.json')
    pack=m07j_runi_overlay.load(r['source_view'],r['family_acceptance'],family.load)
    data=Data(pack);m=data.m
    net=m07_monotone_models.build().cuda()
    controls,slots,n=assemble_controls(pack)
    scale=1/m.raw_sigma[ROWS];fixed=pack['DY_fixed_error_raw'][ROWS-535]
    def numeric():
        x,_=evaluate(controls,net,n)
        v={k:x[j] for k,j in slots.items()}
        discrepancy={k:float(np.max((abs(v['fine']-a)+fixed)*scale)) for k,a in v.items() if k!='fine'}
        return v,discrepancy
    for key in ('trial-0169','trial-0353'):
        with np.load(BASE/(key+'.npz')) as z:models.put(net,z['theta'])
        v,dev=numeric()
        with np.load(REVIEW/(key+'-raw.npz')) as old:
            for role in ROLES:np.testing.assert_allclose((v[role]-old[role][ROWS])*scale,0,atol=1.e-7)
    source=np.load(BASE/'initial.npz')['theta']
    with np.load(BASE/'endpoint.npz') as saved:final=saved['theta'].copy()
    with (out/'trajectory.jsonl').open('x') as f:
        paths=[BASE/'initial.npz',*sorted(BASE.glob('trial-*.npz'))]
        for path in paths:
            with np.load(path) as z:
                models.put(net,z['theta']);pred,_,r=data.model(z['raw'])
            vals,dev=numeric()
            f.write(json.dumps(dict(step=path.stem,joint=float(r@r/764),maxima=dev,
                positive=all(np.min(v)>0 for v in vals.values())))+'\n')
    record(out,'trajectory',rows=ROWS.tolist(),steps=len(paths))
    std=sidis_groups(pack['manifest'],net);fs=sidis_groups(pack['manifests']['fine'],net)
    dy=dy_groups(pack['manifest'],np.arange(535,828))
    findings=[]
    def review(tag,x):
        models.put(net,x)
        s,_=evaluate(std,net,535);d,_=evaluate(dy,net,293)
        raw=np.r_[s,d];fine_s,_=evaluate(fs,net,535)
        pred,pr,r=data.model(raw);v,dev=numeric()
        c=ConstraintMap(m,pack['d0'],data.metric.sigma,raw)
        safe=bool(c.values(raw).min()>0 and np.min(fine_s/m.raw_sigma[:535])>1e-8 and all(a.min()>0 for a in v.values()))
        stat=dict(tag=tag,positive=safe,selected_max_sigma=max(dev.values()),maxima=dev,**data.summarize(pred,r))
        findings.append(stat)
        if safe and stat['selected_max_sigma']<=.05:
            np.savez(out/(tag+'.npz'),theta=x,raw=raw,prediction=pred,fine_sidis=fine_s)
        return stat
    for label,point in [('u169',np.load(BASE/'trial-0169.npz')['theta']),('final',final)]:
        for t in (.15,.25,.35,.45,.55,.65,.75,.85,.9,.95,.975,1.):
            review(f'{label}-interp-{t}',source+t*(point-source))
        for dd in (0.,2.,4.,6.,8.,10.,12.,14.,16.):
            for ds in (0.,2.,4.,6.,8.,10.,12.,14.,16.):
                models.put(net,point)
                with torch.no_grad():
                    net.incoming.raw_widths[5]+=dd
                    net.incoming.raw_widths[7]+=ds
                review(f'{label}-d{int(dd)}-s{int(ds)}',models.flat(net))
        record(out,'scan',label=label,eligible=sum(x['positive'] and x['selected_max_sigma']<=.05 for x in findings))
    save(out/'result.json',dict(source=sha(BASE/'initial.npz'),endpoint=sha(BASE/'endpoint.npz'),rows=ROWS.tolist(),roles=ROLES,scan=findings))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--worker',action='store_true');a=ap.parse_args()
    if a.worker:run(a.out)
    else:
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(a.out.name+'.json')
        lim=dict(total_wall=7200,total_CPU=7200,stage_wall=7200,stage_CPU=7200,RSS_bytes=80*1024**3,event_bytes=256*1024**2)
        spec=dict(owner='workstation-measured-width-diagnosis-20261127',start=time.time(),deadline=time.time()+7200,
                  limits=lim,device=GPU,output=str(a.out),endpoint=sha(BASE/'endpoint.npz'),
                  commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip())
        save(claim,spec);assert json.loads(claim.read_text())==spec
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        sys.exit(local_supervisor.supervise(a.out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=lim))
