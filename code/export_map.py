"""Export a run's evidential map, benchmark confusions and reader results as one JSON file.

  python export_map.py runs/confirm_synthetic   -> runs/confirm_synthetic/evidential_map.json
  python export_map.py runs/confirm_magic       -> runs/confirm_magic/evidential_map.json

Read by plot_guide.py and guide_check.py. Benchmark per cell = B1* (validation-best of the mark-table and image
benchmarks); diagnosis = balanced, prior-corrected. Cell labels: identifiable (detection AUC >= 0.70 and diagnosis
recall >= 0.50), detect-only (AUC >= 0.70, recall < 0.50), blind. Blind cells at the strongest severity carry their
grade from runs/review_results.json (score_review.py): identical in tested pairs / no difference detected / weak
signal / revised (B3 detects).
"""
import collections
import json
import pathlib
import sys

import numpy as np

from score_confirm import is_diagnosis_file

ALL =["healthy", "overfitting", "miscalibration", "label_noise", "class_imbalance", "data_leakage", "distribution_shift"]


def star(a, b):
    return a if b is None or a["val_auc"] >= b["val_auc"] else b


def main(run):
    run = pathlib.Path(run)
    tag = run.name
    meta = json.load(open(run / "meta.json"))
    res = json.load(open(run / "results.json"))
    b2f = run / "b2_results.json"
    b2 = json.load(open(b2f)) if b2f.exists() else {"detection": [], "diagnosis": []}
    specs, fails = meta["specs"], meta["failures"]
    classes = ["healthy"] + fails
    b2det = {(r["failure"], r["level"], r["spec"]): r for r in b2["detection"]}
    b2dia = {(r["level"], r["spec"]): r for r in b2["diagnosis"]}
    rev = run.parent / "review_results.json"
    rev = json.load(open(rev)).get(run.name, {}).get("blind", []) if rev.exists() else []
    grade = {(c["failure"], c["plot"]): c for c in rev}
    top = len(meta["targets"]) - 1
    cells, confusions, bench_bal = [], {}, {}
    for r in res["detection"]:
        f, j = r["failure"], r["level"]
        drow = [d for d in res["diagnosis"] if d["level"] == j][0]
        for sp in specs:
            d = star(r[sp], b2det.get((f, j, sp)))
            g = star(drow[sp], b2dia.get((j, sp)))
            c = np.array(g["confusion"], dtype=float)
            rec = c[classes.index(f), classes.index(f)] / max(c[classes.index(f)].sum(), 1)
            ci = d.get("ci") or [None, None]
            cells.append(dict(failure=f, plot=sp, level=j, detect=round(d["test_auc"], 3), diagnose=round(float(rec), 3),
                              ci=[round(float(x), 3) if x is not None else None for x in ci[:2]],
                              label="identifiable" if d["test_auc"] >= 0.7 and rec >= 0.5 else
                              ("detect-only" if d["test_auc"] >= 0.7 else "blind")))
            g = grade.get((f, sp)) if j == top else None
            if g:
                cells[-1]["evidence"] = g["final"]
                if g.get("b3"):
                    cells[-1]["b3"] = round(g["b3"]["auc"], 3)
    for d in res["diagnosis"]:
        for sp in specs:
            g = star(d[sp], b2dia.get((d["level"], sp)))
            c = np.array(g["confusion"], dtype=float)
            confusions[f"{d['level']}|{sp}"] = (c / np.maximum(c.sum(1, keepdims=True), 1)).round(3).tolist()
            bench_bal[f"{d['level']}|{sp}"] = round(float(np.mean(c.diagonal() / np.maximum(c.sum(1), 1))), 3)

    truth = {rid: k.split("|")[0] for k, m in meta["groups"].items() for rid in m}
    readers = {}
    for fp in sorted(run.glob("responses_*.jsonl")):
        rows = [json.loads(x) for x in open(fp)]
        if not rows:
            continue
        name = rows[0]["model"].split("/")[-1]
        suffix = fp.stem.replace("responses_", "").replace(name, "").strip("_")
        if not is_diagnosis_file(fp.stem):
            continue  # interventions, controls, prompt variants, review tasks: shown elsewhere
        name = name + (f" ({suffix})" if suffix else "")
        conf = collections.defaultdict(lambda: np.zeros((len(classes), len(classes) + 1)))
        asked = collections.Counter()
        for r in rows:
            if r.get("task") == "diagnosis" and r.get("spec") in specs:
                asked[r["spec"]] += 1
            if r.get("task") != "diagnosis" or not isinstance(r.get("parsed"), dict) or r["spec"] not in specs:
                continue
            try:
                v = np.array([float(r["parsed"].get(c, 0) or 0) for c in ALL])
            except (TypeError, ValueError):
                continue
            if v.sum() <= 0:
                continue
            ans = ALL[int(v.argmax())]
            col = classes.index(ans) if ans in classes else len(classes)  # last column = a state not planted here
            conf[r["spec"]][classes.index(truth[r["run_id"]]), col] += 1
        readers[name] = {sp: dict(confusion=(c / np.maximum(c.sum(1, keepdims=True), 1)).round(3).tolist(),
                                  balanced_acc=round(float(np.mean(c.diagonal()[:len(classes)] /
                                                                   np.maximum(c.sum(1), 1))), 3),
                                  answered=round(float(c.sum() / asked[sp]), 3))  # share of items with a usable answer
                         for sp, c in conf.items()}
    data = dict(tag=tag, source=meta.get("source", "synthetic"), failures=fails, classes=classes, plots=specs,
                severities=meta.get("severities", {}),
                levels=meta["targets"], cells=cells, confusions=confusions, bench_balanced=bench_bal, readers=readers)
    if (run / "plotsets.json").exists():  # multi-plot benchmark (strongest severity): singles, pairs, dashboards
        data["plotsets"] = [dict(plots=r["plots"], balanced_acc=round(r["balanced_acc"], 3)) for r in json.load(open(run / "plotsets.json"))]
    out = run / "evidential_map.json"
    json.dump(data, open(out, "w"))
    print(f"wrote {out}: {len(cells)} cells, {len(readers)} readers")


if __name__ == "__main__":
    main(sys.argv[1])
