"""Continue the noiseless refit from reviewed endpoints in separate archived blocks."""
from pathlib import Path
import os
import socket
import subprocess
import sys
import time

import numpy as np
import closure
from closure import refit

NAME = 'prd-closure-continuation-dec08-a01'
DAY = refit.LAB/'staging/20261208'
ARCH = refit.LAB/'archives/20261208'
FIRST = '4f5baf2ec083897d74da499d0cbfda98f7fd167350bdc3cd8c4f377fb7467048'
BLOCKS, ATTEMPTS = 6, 48
PARENT = closure.OUT
if os.environ.get('TMD_CLOSURE_SERIES', 'dec08') == 'dec09':
    PARENT = DAY/f'{NAME}-b06'
    FIRST = '3e9f49dcf8c247541d8c814f597bbf11a58ac6a8d0dae4b50931c72da1e49e0b'
    NAME = 'prd-closure-continuation-dec09-a01'
    DAY = refit.LAB/'staging/20261209'
    ARCH = refit.LAB/'archives/20261209'
    BLOCKS = 24
elif os.environ.get('TMD_CLOSURE_SERIES', 'dec08') != 'dec08':
    raise ValueError('Unknown closure series')

RENEWAL_REASON = 'allocation complete; assess trajectory and renew if still moving'
SERIES_INDEX = int(os.environ.get('TMD_CLOSURE_RENEWAL', '1'))
if SERIES_INDEX != 1:
    if os.environ.get('TMD_CLOSURE_SERIES') != 'dec09' or not 2 <= SERIES_INDEX <= 4:
        raise ValueError('Renewals are registered only for the current Dec 9 trajectory')
    prefix = 'prd-closure-continuation-dec09-a'
    previous = f'{prefix}{SERIES_INDEX-1:02}'
    outcome = refit.read(DAY/f'{previous}-outcome.json')
    if outcome != dict(last_block=BLOCKS, reason=RENEWAL_REASON):
        raise ValueError('Previous series did not finish with an eligible trajectory')
    PARENT = DAY/f'{previous}-b{BLOCKS:02}'
    review = refit.read(PARENT/'review/result.json')
    assert review['admitted'] and review['whole'] and review['pairs'] and review['valid'] == 684
    FIRST = review['endpoint_sha256']
    NAME = f'{prefix}{SERIES_INDEX:02}'

LIMITS = dict(total_wall=14400, stage_wall=14400, total_CPU=60000, stage_CPU=60000,
              RSS_bytes=88*1024**3, event_bytes=768*1024**2)


def block(number):
    return DAY/f'{NAME}-b{number:02d}' if number else PARENT


def progress(parent, out):
    # Compare the complete accepted low-kT profiles at both x, including the peaks.
    movement = []
    for i in range(2):
        with np.load(out/f'recovery-slice{i}.npz') as z:
            low = z['k'] <= .20
            movement.append(float(np.max(abs(z['recovered'][:,low]-z['start'][:,low]))))
    result = refit.read(out/'completion.json')
    before, after = [refit.read(p/'cell/result.json')['selected'] for p in (parent, out)]
    changes = {key:after[key]-before[key] for key in ('joint','data_plus_reference')}
    return dict(delta=changes, max_low_kt_motion=movement, peak_errors=result['peak_errors'],
                score=result['score'], accepted=refit.read(out/'cell/result.json')['accepted'],
                selected_update=after['index'],
                quiet=max(map(abs,changes.values())) < 1e-4 and max(movement) < .001)


def archive(out):
    names = sorted(p.name for p in DAY.glob(out.name+'*') if p == out or p.suffix in ('.log','.json'))
    target = ARCH/(out.name+'.tar.gz')
    with target.open('xb') as stream:
        subprocess.run(['tar','-czf','-','-C',DAY,*names], stdout=stream,check=True)
    subprocess.run(['tar','-dzf',target,'-C',DAY],check=True)
    refit.save(out.with_suffix('.archive.json'),dict(archive=str(target),sha256=refit.sha(target)))


def campaign():
    from tmdlab.local_supervisor import supervise
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=closure.ROOT)
    assert refit.sha(block(0)/'cell/endpoint.npz') == FIRST
    prior = refit.read(block(0).with_suffix('.archive.json'))
    assert prior['sha256'] == refit.sha(Path(prior['archive']))
    for folder in (DAY,ARCH):
        folder.mkdir(exist_ok=True)
    spec = dict(owner='erdos-'+NAME,host=socket.gethostname(),
                revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=closure.ROOT,text=True).strip(),
                parent=FIRST,truth=closure.INPUT['anchors']['MC10'],device='local RTX4090',
                limits_per_stage=LIMITS,blocks=BLOCKS,attempts_per_block=ATTEMPTS,start=time.time(),
                deadline=time.time()+BLOCKS*(LIMITS['total_wall']*2+600),output=str(DAY/NAME))
    claim=refit.CLAIMS/(NAME+'.json')
    refit.save(claim,spec)
    assert refit.read(claim)==spec
    quiet_blocks=int(refit.read(PARENT/'progress.json')['quiet']) if SERIES_INDEX > 1 else 0
    for number in range(1,BLOCKS+1):
        out, parent = block(number), block(number-1)
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip():
            raise RuntimeError('GPU already in use')
        parent_sha = refit.sha(parent/'cell/endpoint.npz')
        cell_claim = refit.CLAIMS/(out.name+'.json')
        ownership = dict(spec, parent=parent_sha, output=str(out), block=number, start=time.time())
        refit.save(cell_claim,ownership)
        assert refit.read(cell_claim)==ownership
        try:
            for mode in ('fit','review'):
                code=supervise(out.with_name(out.name+'-'+mode),
                               [sys.executable,__file__,mode,str(number),parent_sha],limits=LIMITS)
                if code:
                    raise RuntimeError(f'{mode} stopped: {code}')
            report=progress(parent,out)
            refit.save(out/'progress.json',report)
        finally:
            archive(out)
        quiet_blocks = quiet_blocks+1 if report['quiet'] else 0
        if report['selected_update'] == 0 or quiet_blocks >= 2:
            reason = 'selected parent again; inspect optimizer' if report['selected_update']==0 else 'practical stability; review stationarity'
            break
    else:
        reason=RENEWAL_REASON
    refit.save(DAY/(NAME+'-outcome.json'),dict(last_block=number,reason=reason))


if __name__ == '__main__':
    if len(sys.argv)==1:
        campaign()
    else:
        mode, number, expected=sys.argv[1:]
        number=int(number)
        assert mode in ('fit','review') and 1<=number<=BLOCKS
        parent=block(number-1)
        assert refit.sha(parent/'cell/endpoint.npz')==expected
        closure.stage(mode,block(number),ATTEMPTS,parent)
