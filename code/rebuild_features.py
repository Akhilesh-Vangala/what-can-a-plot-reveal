"""Rebuild the plotted values (mark vectors) of a confirmatory run's models from their seeds, without the cluster.

  python rebuild_features.py runs/confirm_synthetic synthetic [--jobs 8] [--limit N]
      -> runs/confirm_synthetic/features.npz   (healthy + strongest-severity training models: what rw_transfer.py needs)

features.npz is not stored in the repository (size); every model is seeded, so it can be regenerated. Each rebuilt
model is checked against two stored records of the original run: its deployment accuracy (meta.json, must be equal)
and its plotted values (rtr_values.json, written from the original features.npz; equal up to 1e-12, i.e. floating-point
rounding of values derived on another CPU). Any mismatch stops the script.
"""
import argparse
import json
import pathlib
import re

import numpy as np
from joblib import Parallel, delayed

import rtr
from plotreveal import plots
from plotreveal.world import apply_failure, healthy_config, train_run


def config(rid, src, meta):
    """The run's configuration, rebuilt exactly as in run_study.py (seed namespace "confirm:main")."""
    m = re.match(r"m_(.+)_L(\d)_(\d+)$", rid)
    if m:
        f, j, i = m.group(1), int(m.group(2)), int(m.group(3))
        return apply_failure(healthy_config("confirm:main", f, j, i, epochs=100, source=src), f, meta["severities"][f][j])
    return healthy_config("confirm:main", "healthy", int(rid.split("_")[-1]), epochs=100, source=src)


def one(rid, src, meta, specs):
    st = train_run(config(rid, src, meta))
    return rid, st["deploy_acc"], {sp: plots.marks_vector(plots.mark_table(st, sp), sp).astype(np.float32) for sp in specs}


def same(a, b, tol=1e-12):
    """Equal up to floating-point rounding of derived values (the stored values were computed on another CPU)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


def exact(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def main(run, src, jobs=8, limit=None):
    run = pathlib.Path(run)
    meta = json.load(open(run / "meta.json"))
    top = len(meta["targets"]) - 1
    keys = ["healthy|None"] + [f"{f}|{top}" for f in meta["failures"]]
    need = [r for k in keys for r, s in meta["groups"][k].items() if s == "train"][:limit]
    print(f"rebuilding {len(need)} models (healthy + strongest severity, training split)", flush=True)
    res = Parallel(n_jobs=jobs, batch_size=4)(delayed(one)(r, src, meta, meta["specs"]) for r in need)
    stored = json.load(open(run / "rtr_values.json"))
    bad_acc = [r for r, acc, _ in res if acc != meta["deploy_acc"][r]]
    bad_val = [(r, sp) for r, _, F in res if r in stored for sp in meta["specs"]
               if not all(same(v, stored[r]["values"][sp][k]) for k, v in rtr.truth_from_vector(F[sp], sp).items())]
    checked = sum(r in stored for r, _, _ in res)
    n_last_bit = sum(not exact(v, stored[r]["values"][sp][k]) for r, _, F in res if r in stored for sp in meta["specs"]
                     for k, v in rtr.truth_from_vector(F[sp], sp).items())
    if bad_acc or bad_val:
        raise SystemExit(f"NOT reproduced: {len(bad_acc)} deployment accuracies differ (e.g. {bad_acc[:3]}), "
                         f"{len(bad_val)} plot value sets differ (e.g. {bad_val[:3]})")
    np.savez_compressed(run / "features.npz", ids=np.array([r for r, _, _ in res]),
                        **{sp: np.stack([F[sp] for _, _, F in res]) for sp in meta["specs"]})
    print(f"reproduced: {len(res)} deployment accuracies exactly, {checked} models' plotted values (all "
          f"{len(meta['specs'])} plots) within 1e-12; {n_last_bit} derived values differ in the last bit -> {run / 'features.npz'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rebuild a run's plotted values from seeds and verify them.")
    ap.add_argument("run")
    ap.add_argument("source")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    main(args.run, args.source, args.jobs, args.limit)
