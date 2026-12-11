"""Fit a new joint-width lineage to the score-only four-start comparison level."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from guard_fit import run
from incoming_scan import CLAIMS, ROOT, local_supervisor
from uds_fit import JointProfile
from uds_seed_check import SEEDS
from ensemble_seed import BATCH, prepared_folder
from uds_width import DAY, WIDTHS, read, save, sha

TARGET = 1.557
LIMITS = dict(total_wall=14400, stage_wall=14400, total_CPU=60000, stage_CPU=60000,
              RSS_bytes=88 * 1024**3, event_bytes=768 * 1024**2)


class FreshProfile(JointProfile):
    def __init__(self, seed, source, previous):
        # JointProfile's historical constructor resolves MC1 and MC2 ancestors.
        # The only available sources here are this seed's frozen state or its own endpoint.
        self.seed = seed
        self.tag = seed + "-uds"
        self.scope = "uds"
        self.strength = 1.
        self.stop_score = TARGET
        self.parent_dir = previous
        self.choice = source
        self.warm_raw = Path(source["point"])
        if previous is not None:
            self.warm_raw = previous / self.tag / "endpoint.npz"
            r = read(self.warm_raw.parent / "result.json")
            assert r["source"] == self.tag and r["endpoint"] == sha(self.warm_raw) and r["verdict"]["admitted"]
        self.start = self.warm_raw

    def reached_shape(self, shapes):
        # All signed shapes are retained, including an outlier at the target score.
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name")
    parser.add_argument("seed", choices=SEEDS | BATCH)
    parser.add_argument("restoration_sha256")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    assert args.steps > 0 and Path(args.run_name).name == args.run_name
    new_seed = args.seed in BATCH
    receipt = (prepared_folder(args.seed) if new_seed else DAY / "uds-fresh-restoration-a01") / "result.json"
    assert sha(receipt) == args.restoration_sha256
    source = read(receipt)[args.seed]
    assert source["rng_seed"] == (SEEDS | BATCH)[args.seed] and source["admitted"]
    assert sha(Path(source["point"])) == source["sha256"]
    profile = FreshProfile(args.seed, source, args.previous)
    if new_seed:
        profile.stop_score = 1.61
    out = DAY / args.run_name
    if args.worker:
        out.mkdir()
        run(out / profile.tag, profile.start, args.steps, .25, profile, profile=profile)
        result = read(out / profile.tag / "result.json")
        save(out / "result.json", dict(source=profile.tag, accepted=result["accepted"],
                                       endpoint=result.get("endpoint"),
                                       scores=result.get("scores")))
        return 0
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
    assert not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip()
    now = time.time()
    spec = dict(owner="workstation-ensemble24-20261202", host=os.uname().nodename,
                start=now, deadline=now+LIMITS["total_wall"], output=str(out),
                commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip(),
                seed=args.seed, rng_seed=(SEEDS | BATCH)[args.seed], widths=WIDTHS, limits=LIMITS,
                source=str(profile.start), sha256=sha(profile.start), restoration=sha(receipt),
                stop_score=profile.stop_score, steps=args.steps, reference_weight=.25)
    claim = CLAIMS / (out.name + ".json")
    save(claim, spec)
    assert read(claim) == spec
    return local_supervisor.supervise(out, [sys.executable, str(Path(__file__).resolve()),
                                           *sys.argv[1:], "--worker"], limits=LIMITS)


if __name__ == "__main__":
    sys.exit(main())
