"""Prompt variants (exploratory control): does rewording the question, or asking the reader to describe the plot
before answering, change the 7-way result?

  python score_variants.py runs/confirm_synthetic   -> runs/confirm_synthetic/VARIANTS_RESULTS.md

Same models and plots as the few-shot and values-as-text controls (healthy + strongest severity; loss curves,
reliability diagram, confusion matrix), same readers. Each reader's balanced accuracy under each variant is compared
with the image benchmark B2 on the same items, exactly as for H5 and H7 (score_confirm.reader_vs_b2), and listed next
to the same reader's plain-prompt accuracy on those items. A re-run of describe-first items whose answer was cut off
by the 600-token limit (tag describe1500, with a larger limit) is listed as its own row.
"""
import collections
import pathlib
import sys

import numpy as np

from score_confirm import CLASSES, Run, is_diagnosis_file, reader_vec, reader_vs_b2

VARIANTS = ("paraphrase", "describe_first")


def balanced(rows, truth):
    """Balanced 7-way accuracy of answered rows; also the number of answered rows."""
    y, p = [], []
    for r in rows:
        v = reader_vec(r)
        if v is not None:
            y.append(truth[r["run_id"]])
            p.append(CLASSES[int(np.argmax(v))])
    y, p = np.array(y), np.array(p)
    return (float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])) if len(y) else float("nan")), len(y)


def main(run):
    R = Run(pathlib.Path(run))
    var = R.responses("responses_*_variants.jsonl")
    plain = {k: v for k, v in R.responses("responses_*.jsonl").items() if is_diagnosis_file(k)}
    L = ["# Prompt variants (exploratory control)", "",
         "Paraphrased question and describe-first prompt on the models and plots of the few-shot and values-as-text "
         "controls (healthy + strongest severity; loss curves, reliability diagram, confusion matrix). Balanced 7-way "
         "accuracy, chance 0.14; B2 = image benchmark on the same items.", ""]
    if not var:
        L.append("(no variant answers in this run)")
    for v in VARIANTS:
        sub = {k: [r for r in rows if r.get("variant") == v] for k, rows in var.items()}
        sub = {k: rows for k, rows in sub.items() if rows}
        if not sub:
            continue
        L += [f"## {v.replace('_', '-')}", ""]
        _, rows = reader_vs_b2(R, sub, v)
        L += [f"- {x}" for x in rows] + ["", "| reader | variant: answered | variant | plain prompt, same items |",
                                          "|---|---|---|---|"]
        for k, rs in sub.items():
            name = k.replace("_variants", "")
            base = name.split("_describe")[0]  # re-run rows compare with the same reader's plain answers
            keys = {(r["run_id"], r["spec"]) for r in rs}
            base_rows = [r for r in plain.get(base, []) if r.get("task") == "diagnosis" and (r["run_id"], r["spec"]) in keys]
            a, n = balanced(rs, R.truth)
            b, m = balanced(base_rows, R.truth)
            L.append(f"| {name} | {n}/{len(rs)} | {a:.3f} | " + (f"{b:.3f} ({m} items)" if m else "not read") + " |")
        L.append("")
    (R.p / "VARIANTS_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
