"""Experimental-only Gaussian replicas of the frozen 764-measurement likelihood."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from copy import copy

import numpy as np

FIT_REV = "f29bc9d5ea75bd0b9fde6c66f0b4c5eb1bbf7bbd"
METRIC_ID = "d1d77b886b526fbc5c239fa4d1e17f77310bdac697dbfb4a898913c6cd0d6a1e"
MASTER = 2026120301
ROOT = (Path(os.environ['TMD_ARCHIVE']) / 'worktrees/m07j-uds-ensemble24-fit2-20261202')


def load_central(root):
    root = Path(root).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
    if revision != FIT_REV or dirty:
        raise ValueError("Expected a clean checkout of the frozen fit implementation")
    sys.path[:0] = [str(root/"analysis/measured-joint"), str(root)]
    from control import packet
    pack = packet()
    metric, mapping = pack["metric"], pack["mapping"]
    if metric.identity != METRIC_ID or tuple(mapping.scored_ids) != metric.row_ids:
        raise ValueError("Pilot metric or scored row order changed")
    ix = mapping.d0_scored_indices
    np.testing.assert_array_equal(metric.data[ix], pack["d0"].data)
    np.testing.assert_array_equal(metric.U[ix], np.zeros_like(metric.U[ix]))
    np.testing.assert_allclose(np.diag(metric.diagonal[ix]), pack["d0"].covariance, rtol=1e-14, atol=0)
    return pack


def draw(metric, master, number):
    if master < 0 or number < 0:
        raise ValueError("Nonnegative seed and realization number required")
    if number == 0:
        return metric.data.copy()
    rng = np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence([master, number])))
    uncorrelated = metric.sqrtD * rng.standard_normal(metric.n)
    correlated = metric.U @ rng.standard_normal(metric.U.shape[1])
    return metric.data + uncorrelated + correlated


def fingerprint(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def write_draw(path, pack, master, number):
    metric = pack["metric"]
    values = draw(metric, master, number)
    meta = dict(schema="pv17-exp-scored-v1", master=master, number=number, rng="PCG64DXSM",
                covariance=metric.identity, mapping=pack["mapping"].identity,
                fit_revision=FIT_REV, numpy_version=np.__version__, sha256=fingerprint(values))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        np.savez_compressed(tmp, metadata=json.dumps(meta,sort_keys=True), data=values, row_ids=metric.row_ids)
        tmp.flush()
        os.link(tmp.name,path)
    return meta


def bind(pack, path):
    """Give a fresh packet the same fixed responses and one coherent observed vector."""
    base = pack["metric"]
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        y = z["data"]
        if (base.identity != METRIC_ID or meta["schema"] != "pv17-exp-scored-v1"
                or meta["rng"] != "PCG64DXSM" or meta["fit_revision"] != FIT_REV
                or meta["covariance"] != base.identity or meta["mapping"] != pack["mapping"].identity
                or tuple(z["row_ids"]) != base.row_ids or fingerprint(y) != meta["sha256"]):
            raise ValueError("Replica identity, scored-row order or payload mismatch")
    np.testing.assert_array_equal(y, draw(base,meta["master"],meta["number"]))
    y.setflags(write=False)
    metric = copy(base)
    metric.data = y
    metric.identity = f'{base.identity}:exp:{meta["sha256"]}'
    block = copy(pack["d0"])
    block.data = y[pack["mapping"].d0_scored_indices]
    block.data.setflags(write=False)
    # The legacy block caches C_D0^{-1} data. Its positive-data constructor is for real observations.
    block._u = block.solve(block.data)
    block._u.setflags(write=False)
    block.identity = f'{block.identity}:exp:{fingerprint(block.data)}'
    return dict(pack, metric=metric, d0=block, arrays=dict(pack["arrays"], data=y),
                experimental_replica=meta)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-root", type=Path, default=ROOT)
    ap.add_argument("--master", type=int, default=MASTER)
    ap.add_argument("--number", type=int, required=True, help="0 is the unfluctuated control")
    ap.add_argument("output", type=Path)
    args=ap.parse_args()
    pack=load_central(args.fit_root)
    meta=write_draw(args.output,pack,args.master,args.number)
    bind(pack,args.output)
    print(json.dumps(meta,indent=2))


if __name__ == "__main__":
    main()
