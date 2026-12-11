"""Verify fit checkpoints and reconstruct the published boundary and kernel ensemble."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from evaluate_fit import Fit

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def compare(rows, curves):
    np.testing.assert_allclose(np.mean(curves, axis=0), values(rows,"mean"), atol=1e-12, rtol=1e-12)
    for key, pct in (("p16",16),("p84",84)):
        np.testing.assert_allclose(np.percentile(curves,pct,axis=0),values(rows,key),atol=1e-12,rtol=1e-12)


def main():
    index = table("ensemble/index.csv")
    assert len(index) == 22
    nets = []
    for row in index:
        path = ROOT/"ensemble"/row["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        with np.load(path, allow_pickle=False) as z:
            for key,count in (("theta",1570),("raw",828),("prediction",764)):
                assert z[key].shape == (count,) and np.isfinite(z[key]).all()
            assert min(z["raw"]) > 0 and min(z["prediction"]) > 0
        nets.append(Fit(path))
    ids = table("tables/scored-rows.csv")
    assert len({r["source_id"] for r in ids}) == 764
    assert sum(r["process"]=="SIDIS" for r in ids) == 471
    assert len({r["denominator_source_id"] for r in ids if r["denominator_source_id"]}) == 64
    kernel = table("tables/soft-kernel.csv")
    compare(kernel,[net.kernel(values(kernel,"bT_GeV_inv")) for net in nets])
    for leg in ("Incoming u","Fragmenting u"):
        rows = [r for r in table("tables/boundary-curves.csv") if r["leg_u"] == leg]
        b = values(rows,"bT_GeV_inv")
        curves = ([net.incoming(b,.2538812,2) for net in nets] if leg == "Incoming u"
                  else [net.outgoing(b,.334425,2) for net in nets])
        compare(rows,curves)
    closure = table("tables/closure-trajectory.csv")
    assert int(closure[-1]["accepted"]) == 1822
    for row in (closure[0],closure[-1]):
        print(f"{row['state']:10s} chi2/N={float(row['chi2_per_point']):.5f}  K_NP(b=2)={float(row['K_b2']):.3f}")
    print("Verified 22 checkpoints, 764 scored rows, 64 denominator-only bins, and all three published ensemble curves.")


if __name__ == "__main__":
    main()
