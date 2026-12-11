"""Independent reference implementation of the combined proton widths and whole-pilot audit."""
import argparse
from pathlib import Path
import sys
import os
import time
import subprocess

import torch
from damping_review import STAGE, TailFloor, read, run, sha
from damping_review import CLAIMS,ROOT,catalog_hash,local_supervisor,save

WIDTHS={'d':.16,'u':.16,'s':.32}


class DirectJointBoundary(TailFloor):
    def __init__(self,base):
        super().__init__(base,16)

    def _rates(self,x,species):
        value=super()._rates(x,species)
        t=self.rate_knots_squared
        shape=1.-4./(4.+t)
        for index,rate in [(5,.16),(6,.16),(7,.32)]:
            value=torch.where(species[:,None]==index,value+rate*shape,value)
        return value


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name');ap.add_argument('point',type=Path)
    ap.add_argument('--worker',action='store_true')
    a=ap.parse_args();out=STAGE/'20261201'/a.name
    if a.worker:run(out,a.point,WIDTHS,'uds',boundary=DirectJointBoundary)
    else:
        src=read(a.point.parent/'result.json')
        assert src['endpoint']==sha(a.point) and src['source'] in {f'MC{i}-uds' for i in range(1,27)} and src['verdict']['admitted']
        limits=dict(total_wall=3600,stage_wall=3600,total_CPU=5400,stage_CPU=5400,RSS_bytes=36*1024**3,event_bytes=512*1024**2)
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        now=time.time()
        spec=dict(owner='workstation-combined-independent-review',host=os.uname().nodename,start=now,
                  deadline=now+3600,limits=limits,revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  catalog=catalog_hash,endpoint=sha(a.point),source=str(a.point),widths=WIDTHS,output=str(out))
        claim=CLAIMS/(a.name+'.json');save(claim,spec);assert spec==read(claim)
        sys.exit(local_supervisor.supervise(out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits))
