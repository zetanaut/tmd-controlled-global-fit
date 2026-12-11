"""Export reviewed noiseless closure checkpoints for the preprint figure."""
import os
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

LAB = (Path(os.environ['TMD_ARCHIVE']))
STAGE = LAB/'staging'
FIT = LAB/'worktrees/m07j-exp-fit-20261203'
DEST = Path(__file__).resolve().parents[2]/'docs/output/pdf/prd-preliminary'
sys.path[:0] = [str(FIT/'analysis/measured-joint'), str(FIT)]
from uds_width import joint_model


def read(path):
    return json.loads(path.read_text())


def kernel(endpoint, expected):
    assert hashlib.sha256(endpoint.read_bytes()).hexdigest() == expected
    with np.load(endpoint) as z, torch.no_grad():
        return joint_model(z['theta']).cs(torch.tensor([1., 2., 4.], dtype=torch.float64)).numpy()


def peaks(block, key):
    values = []
    for i in range(2):
        with np.load(block/f'recovery-slice{i}.npz') as z:
            assert z['k'][0] == 0
            values.extend(z[key][:, 0])
    return values


def export():
    first = STAGE/'20261207/prd-closure-mc10-from18-a02'
    blocks = [first]
    for day in ('20261208','20261209'):
        blocks.extend(sorted(p.parent for p in (STAGE/day).glob('prd-closure-*-b??/completion.json')))
    assert len(blocks) == 40
    injected = read(first/'injection.json')
    rows = []
    for name, key, label in [('MC10','truth','generator'), ('MC18','start','initial')]:
        endpoint = STAGE/'20261201'/f'uds-ensemble24-fit-{name}-a01'/f'{name}-uds/endpoint.npz'
        expected = injected['truth_sha256' if key=='truth' else 'start_sha256']
        score = injected['self_score'] if key=='truth' else injected['initial']['joint']
        rows.append([label,0,score,*peaks(first,key),*kernel(endpoint,expected)])
    n = 0
    previous = injected['start_sha256']
    for block in blocks:
        identity = read(block/'injection.json')
        assert identity['start_sha256'] == previous and identity['sha256'] == injected['sha256']
        review = read(block/'review/result.json')
        assert review['admitted'] and review['valid']==684 and review['replica_sha256']==identity['sha256']
        previous = review['endpoint_sha256']
        n += read(block/'cell/result.json')['accepted']
        rows.append(['review',n,review['scores']['active']['joint'],*peaks(block,'recovered'),
                     *kernel(block/'cell/endpoint.npz',previous)])
    assert n == 1822
    with (DEST/'closure-trajectory.csv').open('w') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['state','accepted','chi2_per_point','u_x0254','d_x0254','u_x0410','d_x0410','K_b1','K_b2','K_b4'])
        writer.writerows(rows)


if __name__ == '__main__':
    export()
