"""Supervise one replica-bound fit or independent CPU reconstruction on the workstation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import replicas

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[2]
LAB = replicas.ROOT.parents[1]
DAY = LAB / "staging/20261201"
ARCH = LAB / "archives/20261201"
DRAWS = DAY / "uds-exp-replica-paired-dec03-a01"
FIT = LAB / "worktrees/m07j-exp-fit-20261203"
REVIEW = LAB / "worktrees/m07j-exp-review-20261203"
REVISIONS = {FIT: "c0ed16e8d209b6e43a9f1bf182f74006b53a1e86",
             REVIEW: "e78af92d8c02daf6c2eff4c4381c77a1533fad75"}
PRECHECK = HERE.with_name("preflight-result.json")
CLAIMS = Path.home() / ".local/state/tmd-global-fit-lab/claims"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure(root):
    for p in (PROJECT, root):
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=p):
            raise ValueError(f"Dirty execution checkout {p}")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() != REVISIONS[root]:
        raise ValueError(f"Execution revision mismatch for {root}")
    sys.path[:0] = [str(root / "analysis/measured-joint"), str(root)]


def inputs(args):
    record = read(PRECHECK)
    row = next(c for c in record["cases"] if c["anchor"] == args.anchor and c["draw"] == args.draw)
    point = DAY / f"uds-ensemble24-fit-{args.anchor}-a01" / f"{args.anchor}-uds/endpoint.npz"
    accepted = read(DAY / f"uds-ensemble24-review-{args.anchor}-a01/result.json")
    if sha(point) != row["endpoint_sha256"] or accepted["endpoint_sha256"] != row["endpoint_sha256"] or not accepted["admitted"]:
        raise ValueError("Parent hash or independent admission mismatch")
    if args.parent_review:
        ledger = DAY / "uds-exp-paired-campaign-dec03-a01/status.json"
        if sha(ledger) != "06720f3d66c945a0df25598616d6e7164a154fec5d047f14e6d9eb8d24c72989":
            raise ValueError("First-block ledger identity mismatch")
        cell = read(ledger)["cells"][f"{args.anchor}_{args.draw}"]
        if cell["review"] != args.parent_review:
            raise ValueError("Continuation review belongs to a different cell")
        parent = Path(cell["point"])
        review = read(DAY / args.parent_review / "result.json")
        if (not review["admitted"] or review["valid"] != 684
                or (review["anchor"], review["draw"]) != (args.anchor, args.draw)
                or not sha(parent) == cell["sha256"] == review["endpoint"]
                or not row["sha256"] == cell["draw_sha256"] == review["replica_sha256"]):
            raise ValueError("Continuation parent, review or draw mismatch")
        with np.load(parent) as checkpoint:
            if checkpoint["replica_sha256"].item() != row["sha256"]:
                raise ValueError("Continuation checkpoint draw mismatch")
        row = dict(row, data_chi2_per_point=review["scores"]["active"]["joint"])
        point = parent
    return row, point, DRAWS / f"draw-{args.draw:03}.npz"


def worker(args, out, row, anchor, draw):
    from control import packet, Data
    central = packet()
    pack = replicas.bind(central, draw)
    target = pack["experimental_replica"]["sha256"]
    if target != row["sha256"]:
        raise ValueError("Draw differs from paired preflight")
    data = Data(pack)
    point = anchor
    if args.fit_name:
        fit_dir = DAY / args.fit_name
        fitted = read(fit_dir / "result.json")
        point = fit_dir / "cell/endpoint.npz"
        if (fitted["anchor"], fitted["draw"], fitted["replica_sha256"], fitted["endpoint"]) != (
                args.anchor, args.draw, target, sha(point)):
            raise ValueError("Fit/review identity mismatch")
        with np.load(point) as z:
            if z["replica_sha256"].item() != target:
                raise ValueError("Checkpoint carries a different observation identity")
    out.mkdir()
    with np.load(point) as z:
        pred, _, resid = data.model(z["raw"])
        start_scores = data.summarize(pred, resid)
        if args.parent_review:
            np.testing.assert_allclose(pred, z["prediction"], rtol=1e-12, atol=1e-12)
    expected = fitted["scores"]["active"]["joint"] if args.fit_name else row["data_chi2_per_point"]
    np.testing.assert_allclose(start_scores["joint"], expected, rtol=0, atol=1e-8)
    save(out / "identity.json", dict(anchor=args.anchor, draw=args.draw, replica_sha256=target,
          parent=sha(point), checkpoint=str(point), implementation=REVISIONS[FIT if args.stage=="fit" else REVIEW]))
    if args.stage == "fit":
        from guard_fit import run
        from uds_fresh_fit import FreshProfile
        profile = FreshProfile(args.anchor, dict(point=str(anchor), admitted=True,
                               scores={"active": start_scores}), None)
        profile.stop_score = None
        run(out / "cell", point, args.steps, .25, profile, profile=profile, packet=pack)
        result = read(out / "cell/result.json")
        endpoint = out / "cell/endpoint.npz"
        if (not result.get("verdict", {}).get("admitted") or result["endpoint"] != sha(endpoint)
                or result["replica_sha256"] != target):
            raise ValueError("Endpoint or experimental identity failed admission")
        with np.load(endpoint) as z:
            assert z["replica_sha256"].item() == target
            pred0, _, r0 = Data(central).model(z["raw"])
            published_score = float(r0 @ r0 / 764)
            saved_pred, _, _ = data.model(z["raw"])
            np.testing.assert_allclose(saved_pred,z["prediction"],rtol=1e-12)
        report = dict(accepted=result["accepted"], selected=result["selected"]["index"],
                      scores=result["scores"], central_chi2_per_point=published_score, endpoint=sha(endpoint))
    else:
        from uds_review import run, DirectJointBoundary, WIDTHS
        run(out / "review", point, WIDTHS, "uds", boundary=DirectJointBoundary, observation_packet=pack)
        audit = read(out / "review/result.json")
        assert audit["admitted"] and audit["whole"] and audit["pairs"] and audit["valid"] == 684
        assert audit["replica_sha256"] == target and audit["endpoint_sha256"] == sha(point)
        np.testing.assert_allclose(audit["scores"]["active"]["joint"], expected, rtol=0, atol=1e-8)
        if args.fit_name:
            np.testing.assert_allclose(audit["scores"]["fine"]["joint"], fitted["scores"]["fine"]["joint"], rtol=0, atol=1e-8)
        report = dict(valid=audit["valid"], admitted=audit["admitted"], scores=audit["scores"],endpoint=sha(point))
    save(out / "result.json", dict(anchor=args.anchor, draw=args.draw, replica_sha256=target,
                                   parent=sha(point), starting_score=start_scores["joint"], **report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "review", "rehearse"])
    parser.add_argument("name")
    parser.add_argument("anchor", choices=["MC10", "MC18"])
    parser.add_argument("draw", type=int, choices=range(5))
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--fit-name")
    parser.add_argument("--parent-review", help="Start a fit from its reviewed first-block endpoint.")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or bool(args.fit_name) != (args.stage == "review"):
        parser.error("review requires a completed fit. Step count must be positive.")
    if args.parent_review and args.stage != "fit":
        parser.error("--parent-review applies to fit only")
    for name in filter(None, [args.name, args.fit_name, args.parent_review]):
        if not name.startswith("uds-exp-") or Path(name).name != name:
            parser.error("Use a local uds-exp- run name")
    root = FIT if args.stage == "fit" else REVIEW
    configure(root)
    row, point, draw = inputs(args)
    out = DAY / args.name
    if args.worker:
        worker(args, out, row, point, draw)
        return 0
    from tmdlab import local_supervisor
    gpu = args.stage == "fit"
    if gpu and subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
        raise RuntimeError("GPU already in use")
    wall, cpu, gib = (14400, 60000, 88) if gpu else (3600, 5400, 36)
    limits = dict(total_wall=wall,stage_wall=wall,total_CPU=cpu,stage_CPU=cpu,RSS_bytes=gib*1024**3,event_bytes=768*1024**2)
    now = time.time()
    spec = dict(owner="local-exp-pilot-20261203", host=os.uname().nodename, start=now, deadline=now+wall,
                limits=limits, implementation=REVISIONS[root], anchor_sha256=sha(point),
                publication_metric=replicas.METRIC_ID, replica_sha256=row["sha256"], draw_file_sha256=sha(draw),
                orchestrator=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
                stage=args.stage, device="RTX4090" if gpu else "CPU", args=vars(args), output=str(out))
    claim = CLAIMS / (args.name+".json")
    save(claim,spec)
    assert read(claim)==spec
    code=local_supervisor.supervise(out, [sys.executable,str(HERE),*sys.argv[1:],"--worker"],limits=limits)
    archive=ARCH/(args.name+"-evidence.tar.gz")
    subprocess.run([sys.executable,str(PROJECT/"analysis/measured-joint-diagnosis/preserve.py"),
                    str(archive),str(DAY),args.name],check=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
