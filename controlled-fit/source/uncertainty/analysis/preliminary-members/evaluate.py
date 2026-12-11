"""Fixed-weight proton and pion member response on the two audited slices."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HDD = (Path(os.environ['TMD_ARCHIVE']))
STAGE = HDD / 'staging/20261201'
REVIEW = HDD / 'worktrees/m07j-12-fullkt-20261203'
ROOT = Path(__file__).resolve().parents[2]
MAIN = (Path(os.environ['TMD_STUDY']))
DEST = HDD / 'staging/20261207' / sys.argv[1]
K = np.unique(np.r_[np.linspace(0,3,121), .0005])
FF_IDS = sorted(np.random.default_rng(20261207).choice(np.arange(1,101),8,replace=False).tolist())
FULL_PION = '--all-pion' in sys.argv
if FULL_PION:
    FF_IDS = list(range(1,101))

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def geometry():
    import torch
    from scipy.special import j0
    sys.path[:0] = [str(REVIEW/'analysis/measured-joint'),str(REVIEW)]
    import early_four as s
    torch.set_num_threads(1)
    assert sha(s.PROOF)==s.PROOF_HASH
    proof=read(s.PROOF)
    net=s.m07_monotone_models.build()
    net.incoming=s.DirectJointBoundary(net.incoming)
    point=STAGE/'uds-ensemble24-fit-MC10-a01/MC10-uds/endpoint.npz'
    assert sha(point)==read(ROOT/'analysis/experimental-replicas/preflight-result.json')['anchors']['MC10']
    with np.load(point) as p: s.models.put(net,p['theta'])
    net.double().eval()
    inputs=s.loader.load_inputs(dict(proof,slices=proof['slices'][:2]))
    result=[]
    for i,(cache,_) in enumerate(inputs):
        review=STAGE/'uds-ensemble24-review-MC10-a01/curves'
        p=STAGE/f'uds-fresh-review-MC4-radial-a01/curves/slice{i}-additional-fixed.jsonl'
        cache.load(dict(path=str(p),sha256=s.JOURNALS[i]))
        if i==0:
            p=STAGE/'../20261127/measured-MC1-intrinsic-169-a02/slice0-additional-fixed.jsonl'
            cache.load(dict(path=str(p),sha256='e2add9ac961fb03878081deaf23229ed61671b7de4cbf1357ca3fe114c5e7bbe'))
        x,z,Q=(cache.context[key] for key in ('x','z','Q_GeV'))
        knots=net.incoming.grid.knots()
        edges=s.core.previous.stable_edges(256.,1.)
        mids=(edges[1:]+edges[:-1])/2
        split=np.union1d(knots[knots>16],mids[mids>16])
        recon=[]
        for order,tail in [(128,32),(192,48)]:
            b,w=s.radial_rule(16.,order,crossings=knots)
            bl,wl=s.core.previous.radial_rule(12288.,tail,1.,crossings=split)
            keep=bl>16.
            b,w=np.r_[b,bl[keep]],np.r_[w,wl[keep]]
            data=np.stack([cache.records[v.hex()] for v in b])
            mu,a,log=data[:,:3].T
            fixed=data[:,3:].reshape(-1,2,6)[:,:,[4,3]].transpose(1,2,0)
            weights=[]
            with torch.no_grad():
                bt=torch.from_numpy(b)
                soft=net.cs(bt).numpy()*np.log(Q/3)
                for leg,(layer,y) in enumerate([(net.incoming,x),(net.outgoing,z)]):
                    factors=[]
                    for pid in (2,1):
                        bd=layer.log_multiplier(bt,torch.full_like(bt,y),torch.full((len(b),),s.INCOMING[pid])).numpy()
                        factors.append(y*np.exp(log+soft+bd)*w*b/(2*np.pi))
                    weights.append(factors)
            kernel=j0(K[:,None]*b)
            weights=np.asarray(weights)
            with np.load(review/f'slice{i}.npz') as ref:
                origin=ref['curves'][[4,3,10,9],0].reshape(2,2)*np.array([x,z])[:,None]
            peak=(weights*fixed).sum(axis=-1)
            np.testing.assert_allclose(peak,origin,atol=2e-7,rtol=2e-5)
            recon.append((mu,a,weights,kernel,fixed))
        result.append((x,z,recon))
    return result

def ffi(lib,symbol,args,ret):
    f=getattr(lib,symbol);f.argtypes=args;f.restype=ret
    return f

def bind_member(kind,member,plan):
    binding=plan[kind]
    name=binding['set_name']; root=Path(binding['root'])
    grid=root/name/f'{name}_{member:04d}.dat'
    info=root/name/(name+'.info')
    digest=sha(grid)
    assert sha(info)==binding['info_sha256']
    if member==0:
        assert digest==binding['member_sha256']
        return root,digest
    # Native central-only ABI: route member bytes through a private zero-slot view.
    # The original release and production runtime are read-only.
    base=DEST/'views'/f'{kind}-{member}'
    dest=base/name
    dest.mkdir(parents=True)
    (dest/info.name).symlink_to(info)
    (dest/(name+'_0000.dat')).symlink_to(grid)
    return base,digest

def evaluate(kind,member,plan,geom):
    from scipy.interpolate import CubicSpline
    libsrc=read(MAIN/'analysis/h03-intake-20260924/manifest-v1.json')['native']
    path=Path(libsrc['binary']) if kind=='pdf' else Path(plan['command'][-1])
    expected=libsrc['binary_sha256'] if kind=='pdf' else read(path.parent/'build-outcome.json')['binary_sha256']
    assert sha(path)==expected
    lib=C.CDLL(str(path))
    I,D,S,P=C.c_int,C.c_double,C.c_char_p,C.c_void_p
    root,digest=bind_member(kind,member,plan)
    roots=[str(root if key==kind else plan[key]['root']).encode() for key in ('pdf','ff')]
    names=[plan[key]['set_name'].encode() for key in ('pdf','ff')]
    cfg=plan['config']
    if kind=='pdf':
        prefix='delivered'
        create=ffi(lib,prefix+'_create',[I]*6+[D]*5+[S]*3,P)
        handle=create(4,1,80,17,0,0,.253473767638242,1.51,np.nextafter(4.75,0),.003,.2,*roots,names[1])
    else:
        prefix='m03_transport'
        create=ffi(lib,prefix+'_create',[I]*7+[D]*6+[S]*4+[I],P)
        handle=create(4,320,33,32,2,3,1,cfg['Q0_GeV'],cfg['alpha_s_Q0'],cfg['mu_min_GeV'],
                      cfg['mu_max_GeV'],.003,.2,*roots,*names,1)
    error=ffi(lib,prefix+'_error',[],S)
    if not handle: raise ValueError(error())
    value=ffi(lib,prefix+'_value',[P,I,I,I,D,D,I],D)
    close=ffi(lib,prefix+'_close',[P],I)
    leg=int(kind=='ff'); curves=[]; errors=[]
    try:
        for x,z,rules in geom:
            lo=min(r[0].min() for r in rules); hi=max(r[0].max() for r in rules)
            assert 1.51<=lo<hi<4.75
            grid=np.linspace(lo,hi,129)
            pieces=np.array([[[value(handle,leg,pid,k,(x,z)[leg],v,0) for k in range(3)]
                              for v in grid] for pid in (2,1)])
            assert np.isfinite(pieces).all(),error()
            pair=[]
            for step,(mu,a,weights,kernel,fixed) in zip((2,1),rules):
                interp=CubicSpline(grid[::step],pieces[:,::step,:],axis=1)(mu)
                series=interp[:,:,0]+a*interp[:,:,1]+a*a*interp[:,:,2]
                if member==0:
                    np.testing.assert_allclose(series,fixed[leg],atol=2e-6,rtol=2e-5)
                pair.append((series*weights[leg])@kernel.T)
            curves.append(pair[1]); errors.append(float(np.max(abs(pair[1]-pair[0]))))
        np.savez_compressed(DEST/f'{kind}-{member}.npz',curves=np.stack(curves),k=K,error=errors,member_sha256=digest)
        print(kind,member,'max refinement',max(errors),flush=True)
    finally:
        assert close(handle)==0
    return max(errors)

def worker():
    DEST.mkdir();geom=geometry()
    inp=MAIN/'run-output/m03o-w-campaign-20261009-attempt01/input-spec.json'
    assert sha(inp)=='dba2917b7139a52a3b59765b37d26ef9189148354c121bceca578433d73735f5'
    ref=next(p for p in read(inp)['common_plans'] if p['nf']==4 and p['set_name']=='NNFF10_PIp_nnlo')
    assert sha(ref['path'])==ref['sha256'];plan=read(ref['path'])
    jobs=[('ff',0)]+[('ff',m) for m in FF_IDS] if FULL_PION else [('pdf',0),('ff',0)]+[('ff',m) for m in FF_IDS]+[('pdf',m) for m in range(1,65)]
    for kind,member in jobs:
        err=evaluate(kind,member,plan,geom)
        if err>1.e-5: raise ValueError(('quadrature/interpolation',kind,member,err))
    (DEST/'completion.json').write_text(json.dumps(dict(ff_members=FF_IDS,pdf_pairs=0 if FULL_PION else 32,anchor='MC10',k=K.tolist())))

if __name__=='__main__':
    if '--worker' in sys.argv:
        worker()
    else:
        sys.path.insert(0,str(ROOT))
        from tmdlab.local_supervisor import supervise
        limits=dict(total_wall=7200,stage_wall=7200,total_CPU=7200,stage_CPU=7200,RSS_bytes=16*1024**3,event_bytes=256*1024**2)
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(DEST.name+'.json')
        spec=dict(code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  limits=limits,start=time.time(),owner='preliminary-prd-local-cpu',output=str(DEST),
                  anchor='MC10',pdf=[] if FULL_PION else list(range(65)),ff=[0,*FF_IDS],gpu=0)
        with claim.open('x') as f: json.dump(spec,f)
        assert read(claim)==spec
        sys.exit(supervise(DEST,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits))
