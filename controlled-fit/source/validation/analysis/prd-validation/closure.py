"""Noiseless within-family recovery. Keep the 764-row covariance and reprofile D0."""
import json
import os
import socket
import subprocess
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'analysis/experimental-replicas'), str(ROOT)]
import refit

OUT = refit.LAB/'staging/20261207/prd-closure-mc10-from18-a02'
INPUT = refit.read(refit.PRECHECK)
STEPS = 24


def point(label):
    path = refit.DAY/f'uds-ensemble24-fit-{label}-a01'/f'{label}-uds/endpoint.npz'
    receipt = refit.read(refit.DAY/f'uds-ensemble24-review-{label}-a01/result.json')
    assert receipt['admitted'] and refit.sha(path) == receipt['endpoint_sha256'] == INPUT['anchors'][label]
    return path


def stage(mode, out=OUT, steps=STEPS, parent=None):
    root = refit.FIT if mode == 'fit' else refit.REVIEW
    refit.configure(root)
    from control import Data, packet
    central = packet()
    metric, block = copy(central['metric']), copy(central['d0'])
    assert metric.identity == INPUT['metric'] and metric.row_ids == tuple(central['mapping'].scored_ids)
    with np.load(point('MC10')) as truth:
        raw = truth['raw']
        target = truth['prediction']
        direct = Data(central).model(raw)[0]
        np.testing.assert_allclose((direct-target)/np.sqrt(metric.diagonal), 0, atol=1e-7)
    target.setflags(write=False)
    digest = refit.replicas.fingerprint(target)
    metric.data = target
    metric.identity += ':closure:'+digest
    block.data = target[central['mapping'].d0_scored_indices]
    block._u = block.solve(block.data)
    block.identity += ':closure:'+digest
    meta = dict(schema='noiseless-closure-v1',sha256=digest,truth_sha256=INPUT['anchors']['MC10'])
    pack = dict(central,metric=metric,d0=block,arrays=dict(central['arrays'],data=target),experimental_replica=meta)
    data = Data(pack)
    check = data.model(raw)[2]
    assert check @ check < 1e-12
    start = point('MC18')
    start_review = refit.DAY/'uds-ensemble24-review-MC18-a01'
    if parent is not None:
        start = parent/'cell/endpoint.npz'
        start_review = parent/'review'
        admission = refit.read(start_review/'result.json')
        assert admission['admitted'] and admission['whole'] and admission['pairs'] and admission['valid'] == 684
        assert admission['endpoint_sha256'] == refit.sha(start) and admission['replica_sha256'] == digest
    with np.load(start) as saved:
        pred, _, residual = data.model(saved['raw'])
        initial = data.summarize(pred, residual)
        if parent is not None:
            assert saved['replica_sha256'].item() == digest
            np.testing.assert_allclose(pred, saved['prediction'], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(initial['joint'], admission['scores']['active']['joint'], rtol=0, atol=1e-8)
    if mode == 'fit':
        out.mkdir()
        refit.save(out/'injection.json',dict(**meta,initial=initial,self_score=float(check@check/764),start_sha256=refit.sha(start)))
        from guard_fit import run
        from uds_fresh_fit import FreshProfile
        profile = FreshProfile('MC18',dict(point=str(start),admitted=True,scores=dict(active=initial)),None)
        profile.stop_score = None
        run(out/'cell',start,steps,.25,profile,profile=profile,packet=pack)
        audit = refit.read(out/'cell/result.json')
        assert audit['verdict']['admitted'] and audit['endpoint'] == refit.sha(out/'cell/endpoint.npz')
        return
    from uds_review import run, WIDTHS, DirectJointBoundary
    fit = out/'cell/endpoint.npz'
    with np.load(fit) as z:
        assert z['replica_sha256'].item() == digest
    run(out/'review',fit,WIDTHS,'uds',boundary=DirectJointBoundary,observation_packet=pack)
    audit = refit.read(out/'review/result.json')
    assert audit['whole'] and audit['pairs'] and audit['valid']==684 and audit['admitted']
    assert audit['replica_sha256']==digest and audit['endpoint_sha256']==refit.sha(fit)
    errors=[]
    for i,x in enumerate((.2538812,.4100563)):
        dirs=[refit.DAY/'uds-ensemble24-review-MC10-a01', start_review, out/'review']
        curves=[]
        for directory in dirs:
            with np.load(directory/'curves'/f'slice{i}.npz') as f:
                curves.append(x*f['curves'][[4,3]])
                if directory==dirs[0]: k=f['kT_GeV'].copy()
                np.testing.assert_array_equal(f['kT_GeV'],k)
        np.savez_compressed(out/f'recovery-slice{i}.npz',truth=curves[0],start=curves[1],recovered=curves[2],k=k)
        errors.append(dict(x=x,initial=(curves[1]-curves[0])[:,0].tolist(),final=(curves[2]-curves[0])[:,0].tolist()))
    refit.save(out/'completion.json',dict(score=audit['scores'],initial=initial,peak_errors=errors))


if __name__ == '__main__':
    if len(sys.argv)>1:
        stage(sys.argv[1])
    else:
        from tmdlab.local_supervisor import supervise
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        limits=dict(total_wall=14400,stage_wall=14400,total_CPU=60000,stage_CPU=60000,RSS_bytes=88*1024**3,event_bytes=768*1024**2)
        claim=refit.CLAIMS/(OUT.name+'.json')
        spec=dict(owner='local-prd-closure',host=socket.gethostname(),start=time.time(),deadline=time.time()+18000,limits=limits,
                  devices=['RTX4090 fit','CPU review'],inputs=INPUT['anchors'],steps=STEPS,output=str(OUT),
                  revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
        refit.save(claim,spec)
        assert refit.read(claim)==spec
        for mode in ('fit','review'):
            result=supervise(OUT.with_name(OUT.name+'-'+mode),[sys.executable,__file__,mode],limits=limits)
            if result: sys.exit(result)
        archive=refit.LAB/'archives/20261207'/(OUT.name+'.tar.gz')
        assert not archive.exists()
        subprocess.run(['tar','-czf',archive,'-C',OUT.parent,OUT.name,OUT.name+'-fit.supervisor.json',OUT.name+'-fit.worker.log',OUT.name+'-review.supervisor.json',OUT.name+'-review.worker.log'],check=True)
        subprocess.run(['tar','-dzf',archive,'-C',OUT.parent],check=True)
        refit.save(OUT.with_suffix('.archive.json'),dict(archive=str(archive),sha256=refit.sha(archive)))
