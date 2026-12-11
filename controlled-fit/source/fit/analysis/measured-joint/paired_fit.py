"""Run a single externally supervised seed/strength cell of the paired study."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from fit import GPU,ROOT,local_supervisor,save,sha
from guard_fit import run
from refit_case import Case,DAY

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('seed',choices=('MC1','MC2'));ap.add_argument('length',type=int,choices=(16,64))
    ap.add_argument('--attempt',default='a01');ap.add_argument('--worker',action='store_true')
    a=ap.parse_args()
    job=Case(a.seed,a.length)
    out=DAY/(job.tag+'-'+a.attempt)
    if a.worker:run(out,job.start,900,tail_case=job)
    else:
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        limits=dict(total_wall=14400,stage_wall=14400,total_CPU=14400,stage_CPU=14400,RSS_bytes=80*1024**3,event_bytes=768*1024**2)
        spec=dict(owner='local-paired-tail-fit-20261128',seed=a.seed,length=a.length,reference_weight=0,
                  commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  start=time.time(),deadline=time.time()+14400,parent=sha(job.start),warm_guard=sha(job.warm_raw),
                  limits=limits,output=str(out),device=GPU,max_accepted=900,post_crossing_updates=100)
        claim=Path.home()/'.local/state/tmd-global-fit-lab/claims'/(out.name+'.json')
        save(claim,spec);assert json.loads(claim.read_text())==spec
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        sys.exit(local_supervisor.supervise(out,[sys.executable,__file__,*sys.argv[1:],'--worker'],limits=limits))
