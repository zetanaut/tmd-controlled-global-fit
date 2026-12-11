"""Initialize one preregistered ensemble seed with the established positivity restoration."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from uds_restore_signs import restore
from uds_seed_check import (CLAIMS, DAY, LIMITS, ROOT, WIDTHS, Data, WholeGuard, evaluate_point,
                            joint_model, local_supervisor, m07_monotone_models, models, packet,
                            read, save, sha)

BATCH = {f"MC{i}": 2026120200 + i for i in range(5, 27)}


def prepared_folder(name):
    campaign = "ensemble8" if int(name[2:]) <= 8 else "ensemble24"
    attempt = "a02" if name in {"MC9", "MC10"} else "a01"
    return DAY / f"uds-{campaign}-seed-{name}-{attempt}"


def prepare(name, out):
    out.mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = BATCH[name]
    pack = packet()
    data, bank = Data(pack), WholeGuard(pack)
    theta = models.flat(m07_monotone_models.build(seed=seed))
    assert theta.shape == (1570,)
    model = joint_model(theta)
    initial = evaluate_point(model, theta, data, bank, out / "factory.npz", seed)
    save(out / "factory.json", initial)
    if initial["admitted"]:
        result = initial
    else:
        theta = restore(out / "restoration", pack, model, seed)
        models.put(model, theta)
        result = evaluate_point(model, theta, data, bank, out / "prepared.npz", seed)
    save(out / "result.json", {name: result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", choices=BATCH)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    out = prepared_folder(args.seed)
    if args.worker:
        prepare(args.seed, out)
    else:
        assert not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT)
        now=time.time()
        spec=dict(owner="workstation-ensemble24-20261202",host=os.uname().nodename,start=now,
                  deadline=now+LIMITS["total_wall"],limits=LIMITS,output=str(out),
                  commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  roster=BATCH,seed=args.seed,rng_seed=BATCH[args.seed],widths=WIDTHS,
                  mode="independent factory draw and within-seed positivity restoration")
        claim=CLAIMS/(out.name+".json")
        save(claim,spec)
        assert read(claim)==spec
        sys.exit(local_supervisor.supervise(out,[sys.executable,str(Path(__file__).resolve()),args.seed,"--worker"],
                                            limits=LIMITS))
