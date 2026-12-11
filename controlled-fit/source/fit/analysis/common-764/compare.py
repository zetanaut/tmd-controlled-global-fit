"""Frozen-checkpoint diagnostic on the 764-measurement view, no optimization."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis/m07j-CDFII-stageC-20261113"))
import family
from scripts.review_m07_saved_chain import checked, bound
from tmdlab import local_supervisor, m07_streaming, m07j_runi_overlay, models, m07_monotone_models
from tmdlab.io import sha
from tmdlab.m07_control_reuse import projection, theta_key
from tmdlab.o02_assembly import transform

STORE = (Path(os.environ['TMD_ARCHIVE']))
STAGE = STORE / "staging"
LOCAL = (Path(os.environ['TMD_STUDY']))
CURRENT = LOCAL / "run-output/m07j-runI-row768-repair-short-20261123-attempt04"
FITS = {
    "N1": STAGE / "20261107/m07i-qualified-N1-residency-fit/attempt01-GPU",
    "N2": STAGE / "20261103/m07i-N2-recovered-current19-first-fit/attempt01-GPU",
    "MC1": CURRENT,
}
HASHES = ["98f85c0f019f6f76e734785e43b87f2e286caf79cf49c40b1e0d3d0d9185a44e",
          "aaa68699ac42f196dc1798c193c2117c1b1e750a0ab38138a946ab7e9c0d554a",
          "db96379e7b89627ca05cbf54af981bf05c16c62dc9f1eb2a536c706fbfe9c85b"]
THETAS = ["141d0dafc04a07ade46cd0cd3cb23145b257634b5c0091bced7e01af2799ba23",
          "2130923f7c9e0300c63a3a6a7a547fc34a4702d77540d8d1739ddc3680ae6e9c"]
LIMITS = dict(total_CPU=7200, total_wall=7200, stage_CPU=7200, stage_wall=7200,
              RSS_bytes=24*1024**3, event_bytes=64*1024**2)
GPU = "8a52c480-835f-a522-42bd-cc144e59e44e"


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def experiment(row):
    name = row.split("/")[-1].split(":")[0]
    if name.startswith("DY."):
        return name.split(".")[1]
    return "COMPASS" if "compass" in name.lower() else "HERMES"


def run(out):
    import torch
    out.mkdir()
    report = checked(CURRENT / "report.json")
    assert report["identity"].startswith("cc65109c") and report["likelihood_updates"] == 78
    packet = m07j_runi_overlay.load(report["source_view"], report["family_acceptance"], family.load)
    view = checked(bound(report["source_view"]))
    metric, mapping = packet["metric"], packet["mapping"]
    ids = list(mapping.scored_ids)
    groups = np.array([experiment(row) for row in ids])
    assert len(ids) == 764 and sum(groups == "E288_400") == 78
    parent = STAGE / "20261103/m07i-N1-N2-saved-observable-comparison/attempt01"
    for filename, indices, current_ids, expected in (
        ("observable-predictions.csv", view["scored_parent_indices"], ids,
         "edefa3c350de83237e8969fe58f0cf58f8c6d5245aa1d602f7886cd6763524ac"),
        ("raw-native-rows.csv", view["raw_parent_indices"], list(mapping.raw_ids),
         "c516d8fe0e97160c3c66eb036318c15fd97c9fdb8983a9596495a85eef2ac44e")):
        assert sha(parent / filename) == expected
        with (parent / filename).open() as stream:
            original = list(csv.DictReader(stream))
        assert [original[i]["raw_id"] for i in indices] == current_ids
    states, rows = {}, {}
    results = {"metric": metric.identity, "family": packet["numerical_family_identity"], "scores": {}}

    def score(label, raw, saved_prediction=None):
        prediction, _ = transform(raw, mapping, packet["d0"], require_positive=False)
        if saved_prediction is not None:
            np.testing.assert_allclose((prediction-saved_prediction)/metric.sigma, 0, atol=1e-9)
        # The signed quadratic remains diagnostic if a point fails positivity.
        b = (metric.data - prediction)/metric.sqrtD
        eta = np.linalg.solve(np.eye(metric.W.shape[1]) + metric.W.T @ metric.W, metric.W.T @ b)
        adjusted = b - metric.W @ eta
        q = float(adjusted @ adjusted + eta @ eta)
        assert abs(q - float((metric.data-prediction) @ metric.solve(metric.data-prediction))) < 1e-7
        bad = np.flatnonzero(raw <= 0)
        info = dict(q=q, per_point=q/764, nuisance=float(eta@eta), negative_raw=bad.tolist(),
                    adjusted={g:float(adjusted[groups==g]@adjusted[groups==g]) for g in sorted(set(groups))})
        if len(bad)==0:
            strict, _ = transform(raw, mapping, packet["d0"], require_positive=True)
            assert abs(metric.describe(strict, row_ids=ids)["q"]-q)<1e-7
        results["scores"][label] = info
        rows[label] = (prediction, adjusted)
        np.savez(out / (label + ".npz"), raw=raw, prediction=prediction, adjusted=adjusted, nuisance=eta)
        print(label, info, flush=True)

    assert sha(ROOT/"tmdlab/models.py") == "8c0e57c6a40af7935ae73257d67071f7984033d23079214e121b06c78cc2c496"
    for (name, fit), expected in zip(FITS.items(), HASHES, strict=True):
        state = checked(fit / "final-state.json")
        arr = bound(state["arrays"])
        assert sha(arr)==expected
        with np.load(arr) as data:
            theta, raw, pred = [data[state["value"][k]["array"]] for k in ("theta","raw","prediction")]
        if name != "MC1":
            assert theta_key(theta) == THETAS[list(FITS).index(name)]
            raw, pred = raw[view["raw_parent_indices"]], pred[view["scored_parent_indices"]]
        states[name] = theta
        score(name+"-saved",raw,pred)
    save(out/"saved.json",results)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prop = torch.cuda.get_device_properties(0)
    assert str(prop.uuid).lower().removeprefix("gpu-") == GPU
    torch.cuda.set_per_process_memory_fraction(4*1024**3/prop.total_memory)
    deadline = time.monotonic()+LIMITS["total_wall"]-60
    previous = STAGE/"20261124/common-764-a02"
    active_hashes = {"N1":"c4ef5a103bc298b223241617939dd6fa25bc23a389c19ce5f9089c1fa6ea7b7f",
        "N2":"e8657d04f523343ab4fed45d53ad9bd128feaac89a00bf63f698551f01d9c04e",
        "MC1":"25f0d617f84709cd1de1c2d01642721eb06c909da049b34cba68157e4b977826"}
    for role in ("active","fine"):
        manifest = packet["manifests"][role]
        raw = {}
        if role=="active":
            for name,h in active_hashes.items():
                source=previous/(name+"-active.npz")
                assert sha(source)==h
                with np.load(source) as z:
                    raw[name]=z["raw"]
        else:
            final_fine=checked(CURRENT/"fit-u5-b0-numeric-fine.json")
            assert final_fine["arrays"]["sha256"]=="cbd33ec51c2cf341abd2591f482e206efb6f63d2d9c94ceb537deb7e7e4b50b2"
            with np.load(bound(final_fine["arrays"])) as z:
                np.testing.assert_array_equal(z[final_fine["value"]["theta"]["array"]],states["MC1"])
                raw["MC1"]=z[final_fine["value"]["raw"]["array"]]
            for name in ("N1","N2"):
                raw[name]=np.full(828,np.nan)
            assert [i for i,e in enumerate(manifest["entries"]) if e["kind"]=="D0"]==list(range(820,828))
            blocks = [list(range(a,min(a+32,736))) for a in range(0,736,32)]
            blocks += [list(range(a,min(a+4,820))) for a in range(736,820,4)]
            blocks += [list(range(820,828))]
            for block in blocks:
                projected=projection(manifest,block)
                engine=m07_streaming.StreamingEvaluator(projected,models.build(),device="cuda:0",
                                                         host_bytes=12*1024**3,deadline=deadline)
                for name in ("N1","N2"):
                    v,grad=engine.evaluate(states[name],row_ids=engine.raw_ids,deadline=deadline)
                    assert grad is None and np.isfinite(v).all()
                    raw[name][block]=v
                del engine
                np.savez(out/f"fine-block-{block[0]}.npz",indices=block,N1=raw["N1"][block],N2=raw["N2"][block])
                print(role,block[-1],flush=True)
        for name, vector in raw.items():
            score(name+"-"+role,vector)
        if role=="active":
            np.testing.assert_allclose((rows["MC1-active"][0]-rows["MC1-saved"][0])/metric.sigma,0,atol=1e-8)
        save(out/(role+".json"),results)
    results["motion"] = {}
    for name in FITS:
        active, fine, saved = [rows[name+"-"+k][0] for k in ("active","fine","saved")]
        delta = (active-saved)/metric.sigma
        refine = (fine-active)/metric.sigma
        results["motion"][name] = dict(max_saved_active_sigma=float(max(abs(delta))),
            max_fine_active_sigma=float(max(abs(refine))), max_fine_row=ids[np.argmax(abs(refine))],
            rms_fine_active_sigma=float(np.sqrt(np.mean(refine**2))))
    with (out/"rows.csv").open("x") as stream:
        w=csv.writer(stream)
        w.writerow(["source_id","group","measurement","marginal_sigma"]+
                   [column for name in rows for column in (name+"_prediction",name+"_adjusted_pull")])
        for i,row in enumerate(ids):
            w.writerow([row,groups[i],metric.data[i],metric.sigma[i]]+
                       [v[i] for vectors in rows.values() for v in vectors])
    save(out/"result.json",results)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--worker",action="store_true")
    args=p.parse_args()
    if args.worker:
        run(args.out)
    else:
        assert not subprocess.check_output(["git","status","--porcelain"],cwd=ROOT)
        claim = Path.home()/".local/state/tmd-global-fit-lab/claims"/(args.out.name+".json")
        spec=dict(owner="workstation-common-764-diagnostic",started=time.time(),deadline=time.time()+7200,
                  commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  hashes=HASHES,view="53305b10",overlay="23861a88",output=str(args.out),limits=LIMITS,
                  GPU_UUID=GPU, max_GPU_bytes=4*1024**3, fits=0, max_forward_calls=162)
        save(claim,spec)
        assert json.loads(claim.read_text())==spec
        sys.exit(local_supervisor.supervise(args.out,[sys.executable,__file__,str(args.out),"--worker"],limits=LIMITS))
