"""Local incoming-only test of the historical DY empirical-reference distance."""
import os
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tmdlab.m06_intrinsic_lowkt import INCOMING, PIDS

PAPER = (Path(os.environ['TMD_DY_STUDY']))
CAMPAIGN = PAPER / 'systematics/dataset_identifiability_campaign_2026'
TABLE = CAMPAIGN / 'summaries/exact_baseline_fnp_median/fnp_median.csv'
TABLE_SHA = '596265ecdbce156b549883d86d92799aa1902a5e5c7440cae95a9fb97505ec04'
X = np.array([.001,.003,.01,.03,.1,.2,.4,.7])
STAGE = (Path(os.environ['TMD_ARCHIVE']) / 'staging/20261127')
PARENTS = {'MC1':'f25af8c31ffc0bf88c167446722fad973f1c60d040cd990d4db2c401a7b88a3d',
           'MC2':'acb7847dbce0a3edf644f53be7811786446bbc8271d3ae8a85ad3050264948b9'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def parent(name):
    path = STAGE / f'measured-{name}-fixed-target-a01/endpoint.npz'
    if sha(path) != PARENTS[name]:
        raise ValueError('checkpoint SHA-256 mismatch')
    return path

def historical_grid():
    # The source training routine constructs the 641-point rule in native float32.
    b = torch.linspace(.0001,8.,641,dtype=torch.float32).double().numpy()
    return b[(b >= .1) & (b <= 2.)]

def interpolate(frame,b,col):
    out=[]
    for x in X:
        rows=frame[np.isclose(frame['x'],x,rtol=1e-7,atol=0)]
        if len(rows)!=321 or np.any(np.diff(rows['bT'])<=0) or rows['bT'][0]>b.min() or rows['bT'][-1]<b.max():
            raise ValueError('historical radial grid incomplete')
        out.append(np.interp(b,rows['bT'],rows[col]))
    return np.asarray(out)

class Reference:
    def __init__(self,device):
        if sha(TABLE)!=TABLE_SHA:
            raise ValueError('historical 24-seed median SHA-256 mismatch')
        frame=np.genfromtxt(TABLE,delimiter=',',names=True)
        b=historical_grid()
        target=interpolate(frame,b,'F_NP')
        self.target=torch.as_tensor(target,device=device)
        self.b=torch.as_tensor(b,device=device)
        self.x=torch.tensor(X,device=device)
        self.species=torch.tensor([INCOMING[p] for p in PIDS],device=device)

    def factors(self,net,b):
        return net.incoming.log_multiplier(b[None,None,:],self.x[None,:,None],
                                            self.species[:,None,None]).exp()

    def fractional(self,net):
        return (self.factors(net,self.b)-self.target)/self.target.clamp_min(.10)

    def residuals(self,net,weight):
        # Each (flavor,x) radial RMS retains exactly the scalar squared loss and gradient.
        v=self.fractional(net)
        return torch.linalg.vector_norm(v,dim=-1).flatten()*(764.*weight/v.numel())**.5

    def evaluate(self,net,weight,jac):
        with torch.set_grad_enabled(jac):
            y=self.residuals(net,weight)
            J=None
            if jac:
                incoming=tuple(net.incoming.parameters())
                g=torch.autograd.grad(y,incoming,grad_outputs=torch.eye(len(y),device=y.device,dtype=y.dtype),
                                      is_grads_batched=True)
                block=torch.cat([a.reshape(len(y),-1) for a in g],dim=1).detach().cpu().numpy()
                assert list(net.named_parameters())[0][0].startswith('incoming.')
                J=np.zeros((len(y),sum(a.numel() for a in net.parameters())))
                J[:,:block.shape[1]]=block
            return y.detach().cpu().numpy(),J
