"""Screen two independent factory starts against the existing combined-width model."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from incoming_scan import CLAIMS, ROOT, local_supervisor
from uds_width import (DAY, WIDTHS, Data, WholeGuard, joint_model, m07_monotone_models,
                       models, packet, read, save, sha)

SEEDS = {"MC3": 2026120103, "MC4": 2026120104}
OUT = DAY / "uds-fresh-seeds-a01"
LIMITS = dict(total_wall=3600, stage_wall=3600, total_CPU=16000, stage_CPU=16000,
              RSS_bytes=76 * 1024**3, event_bytes=512 * 1024**2)



def evaluate_point(model, theta, data, bank, point, seed):
    roles = bank.raw_rules(model)
    verdict = bank.verdict(roles)
    scores = {}
    for role in ("active", "fine"):
        prediction, _, residual = data.model(roles[role])
        scores[role] = data.summarize(prediction, residual)
    np.savez_compressed(point, theta=theta, raw=roles["active"],
                        **{"role_" + key: value for key, value in roles.items()})
    return dict(rng_seed=seed, point=str(point), sha256=sha(point), scores=scores, **verdict)


def screen(out, restore):
    out.mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    pack = packet()
    data = Data(pack)
    bank = WholeGuard(pack)
    results = {}
    if restore:
        assert sha(OUT / "result.json") == "4fd04788f5914922aee10fe0daacb25ca1ba44a7f8c7822041dc4f78dfbe16d1"
        originals = read(OUT / "result.json")
        from uds_restore_signs import restore as restore_seed
    vectors = []
    for name, seed in SEEDS.items():
        theta = models.flat(m07_monotone_models.build(seed=seed))
        assert theta.size == 1570 and all(not np.array_equal(theta, x) for x in vectors)
        vectors.append(theta)
        model = joint_model(theta)
        if restore:
            original = originals[name]
            path = Path(original["point"])
            assert sha(path) == original["sha256"] and original["rng_seed"] == seed
            with np.load(path) as saved:
                np.testing.assert_array_equal(theta, saved["theta"])
            theta = restore_seed(out / (name + "-restoration"), pack, model, seed)
            models.put(model, theta)
        results[name] = evaluate_point(model, theta, data, bank, out / (name + ".npz"), seed)
        print(name, seed, "whole pilot admitted", results[name]["admitted"], flush=True)
        save(out / (name + ".json"), results[name])
    save(out / "result.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    out = DAY / "uds-fresh-restoration-a01" if args.restore else OUT
    if args.worker:
        screen(out, args.restore)
    else:
        assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        now = time.time()
        spec = dict(owner="workstation-fresh-uds-20261201", host=os.uname().nodename,
                    start=now, deadline=now+LIMITS["total_wall"], output=str(out),
                    commit=commit, seeds=SEEDS, widths=WIDTHS, limits=LIMITS,
                    inputs="same authenticated whole-pilot coefficient bank as uds-profiles-b01",
                    mode="sign restoration" if args.restore else "factory screen", measured_updates=0)
        claim = CLAIMS / (out.name + ".json")
        save(claim, spec)
        assert read(claim) == spec
        sys.exit(local_supervisor.supervise(out, [sys.executable, str(Path(__file__).resolve()),
                                                  *sys.argv[1:], "--worker"], limits=LIMITS))
