"""Secondary analyses on the confirmatory runs.

  python score_secondary.py runs/confirm_synthetic runs/confirm_magic   -> <first run>/SECONDARY_RESULTS.md (+ .json)

1. No-plot (prior-only) baseline: each reader answered the same question with the plot hidden. We report how often its
   answer WITH the plot equals its answer WITHOUT it (same plot type), and the balanced accuracy of the no-plot answer.
2. Over-claiming: reader probability on its top answer minus the benchmark (B1*, prior-corrected) posterior on that
   same answer for the same item; share of confident answers (≥ 0.7) where the benchmark is
   uncertain (top posterior < 0.5); hedging AUC = AUC of "cannot tell" against benchmark entropy (0.5 = unrelated).
3. Regression of reader correctness ~ plot + failure + reader, two ways. (a) Logistic GEE clustered by model run
   (exchangeable correlation), readers as fixed effects: population-averaged log-odds, cluster-robust SEs. (b) The
   mixed-effects logistic model named in the plan, fitted with lme4 (glmm.R): random intercepts for run and reader,
   a likelihood-ratio test of plot x failure, and, on the intervention items, condition (plain / badge / companion /
   both) as a fixed effect. The full plot x failure x condition model is not identifiable (some failures are never
   answered correctly), so condition enters as a main effect. Needs Rscript with lme4 (env RSCRIPT, default on PATH).
"""
import collections
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
import statsmodels.formula.api as smf

from score_confirm import CLASSES, Run, bal_acc, is_diagnosis_file, reader_vec


def readers_of(R):
    return {k: v for k, v in R.responses("responses_*.jsonl").items() if is_diagnosis_file(k)}


def no_plot(R, L, out):
    L += [f"### No-plot baseline — {R.p.name}", "",
          "| reader | answer unchanged by seeing the plot | no-plot balanced acc | with-plot balanced acc |", "|---|---|---|---|"]
    for name, rows in readers_of(R).items():
        prior = {r["spec"]: reader_vec(r) for r in rows if r.get("task") == "prior_only"}
        prior = {s: CLASSES[int(np.argmax(v))] for s, v in prior.items() if v is not None}
        if not prior:
            L.append(f"| {name} | (no no-plot items in this set) | | |")
            continue
        same, pred_p, pred_r, tr = [], {}, {}, {}
        for r in rows:
            if r.get("task") != "diagnosis" or r["spec"] not in prior:
                continue
            v = reader_vec(r)
            if v is None:
                continue
            k = (r["run_id"], r["spec"])
            pred_r[k], pred_p[k], tr[k] = CLASSES[int(np.argmax(v))], prior[r["spec"]], R.truth[r["run_id"]]
            same.append(pred_r[k] == pred_p[k])
        ks = list(tr)
        a_p, a_r = bal_acc(pred_p, tr, ks, R.classes), bal_acc(pred_r, tr, ks, R.classes)
        out[f"{R.p.name}|{name}|no_plot"] = dict(unchanged=float(np.mean(same)), no_plot_acc=a_p, with_plot_acc=a_r)
        L.append(f"| {name} | {np.mean(same):.0%} | {a_p:.3f} | {a_r:.3f} |")
    L.append("")


def over_claim(R, L, out):
    L += [f"### Over-claiming and hedging — {R.p.name}", "",
          "| reader | items | over-claim index | confident where benchmark uncertain | cannot-tell rate | hedging AUC |",
          "|---|---|---|---|---|---|"]
    posts = {j: {sp: R.dia_post(j, sp) for sp in R.meta["specs"]} for j in range(R.top + 1)}
    for name, rows in readers_of(R).items():
        over, amb, ct, ent = [], [], [], []
        for r in rows:
            if r.get("task") != "diagnosis":
                continue
            p_raw = r.get("parsed")
            v = reader_vec(r)
            j = R.level.get(r["run_id"])
            j = R.top if j is None else j
            p = posts[j][r["spec"]].get(r["run_id"])
            if p is None or not isinstance(p_raw, dict):
                continue
            ct.append(bool(p_raw.get("cannot_tell")))
            ent.append(float(-(p * np.log(p + 1e-12)).sum()))
            if v is not None:
                over.append(v.max() - p[int(np.argmax(v))])
                amb.append(v.max() >= 0.7 and p.max() < 0.5)
        hed = roc_auc_score(ct, ent) if len(set(ct)) == 2 else float("nan")
        out[f"{R.p.name}|{name}|over_claim"] = dict(n=len(over), over_claim=float(np.mean(over)), confident_ambiguous=float(np.mean(amb)),
                                                     cannot_tell=float(np.mean(ct)), hedging_auc=hed)
        L.append(f"| {name} | {len(over)} | {np.mean(over):+.2f} | {np.mean(amb):.0%} | {np.mean(ct):.0%} | {hed:.2f} |")
    L.append("")


def answers(R, rows, reader, **extra):
    recs = []
    for r in rows:
        v = reader_vec(r) if r.get("task") == "diagnosis" else None
        if v is not None:
            recs.append(dict(correct=int(CLASSES[int(np.argmax(v))] == R.truth[r["run_id"]]), plot=r["spec"],
                             failure=R.truth[r["run_id"]], run=r["run_id"], reader=reader, **extra))
    return recs


def glmm(d):
    with tempfile.TemporaryDirectory() as tmp:
        d.to_csv(f"{tmp}/d.csv", index=False)
        subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(pathlib.Path(__file__).parent / "glmm.R"),
                        f"{tmp}/d.csv", f"{tmp}/m.json"], check=True)
        return json.load(open(f"{tmp}/m.json"))


def glmm_table(m, L):
    L += ["| term | log-odds | SE | 95% CI excludes 0 |", "|---|---|---|---|"]
    for t, (b, se) in m["fixed"].items():
        if abs(b) > 10:  # separation, as for the GEE
            L.append(f"| {t} | never correct (no estimate) | — | — |")
        else:
            L.append(f"| {t} | {b:+.2f} | {se:.2f} | {'yes' if abs(b) > 1.96 * se else 'no'} |")
    L.append("")


def mixed(R, L, out):
    recs = []
    for name, rows in readers_of(R).items():
        recs += answers(R, rows, name.replace("_core", ""))
    d = pd.DataFrame(recs)
    d["plot"] = pd.Categorical(d["plot"], categories=["lc_loss"] + sorted(set(d["plot"]) - {"lc_loss"}))
    d["failure"] = pd.Categorical(d["failure"], categories=["healthy"] + sorted(set(d["failure"]) - {"healthy"}))
    m = smf.gee("correct ~ C(plot) + C(failure) + C(reader)", groups="run", data=d,
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    fe = pd.DataFrame({"coef": m.params, "sd": m.bse})
    rho = float(m.model.cov_struct.dep_params)
    L += [f"### Regression of reader correctness (logistic GEE, clustered by model run) — {R.p.name}", "",
          f"{len(d):,} reader answers, {d['run'].nunique():,} model runs, {d['reader'].nunique()} readers; within-run "
          f"correlation {rho:.2f}. Log-odds of a correct answer; reference = loss curves, healthy model, first reader.",
          "", "| term | log-odds | SE | 95% CI excludes 0 |", "|---|---|---|---|"]
    for t, row in fe.iterrows():
        lo, hi = row.coef - 1.96 * row.sd, row.coef + 1.96 * row.sd
        if abs(row.coef) > 10:  # separation: no correct answers in this category, the estimate diverges
            L.append(f"| {t} | never correct (no estimate) | — | — |")
        else:
            L.append(f"| {t} | {row.coef:+.2f} | {row.sd:.2f} | {'yes' if lo > 0 or hi < 0 else 'no'} |")
    L.append("")
    vc = {"within_run_correlation": rho}
    out[f"{R.p.name}|gee"] = dict(n=len(d), fixed={t: [float(a), float(b)] for t, (a, b) in fe.iterrows()},
                                  random_sd=vc)

    m = glmm(d[["correct", "plot", "failure", "run", "reader"]])
    ix = m["interaction"]
    L += [f"### Mixed-effects logistic regression (lme4) — {R.p.name}", "",
          f"correct ~ plot + failure + (1 | run) + (1 | reader); same {m['n']:,} answers. Random-intercept SD: run "
          f"{m['random_sd']['run']:.2f}, reader {m['random_sd']['reader']:.2f}. Conditional log-odds; reference = loss "
          f"curves, healthy model. Plot x failure interaction: χ²({ix['df']:.0f}) = {ix['chisq']:.1f}, "
          f"p {'< 0.001' if ix['p'] < 0.001 else f'= {ix["p"]:.3f}'}."
          + ("" if m["converged"] else f" Convergence warning: {m['warnings']}"), ""]
    glmm_table(m, L)
    out[f"{R.p.name}|glmm"] = m

    recs = []
    for fp in sorted(R.p.glob("responses_*_iv.jsonl")):
        model = fp.stem.replace("responses_", "").replace("_iv", "")
        iv = [json.loads(x) for x in open(fp)]
        keys = {(r["run_id"], r["spec"]) for r in iv}
        plain = [r for r in map(json.loads, open(R.p / f"responses_{model}.jsonl"))
                 if r.get("task") == "diagnosis" and (r["run_id"], r["spec"]) in keys]
        for c in ("badge", "companion", "badge_companion"):
            recs += answers(R, [r for r in iv if r["condition"] == c], model, condition=c)
        recs += answers(R, plain, model, condition="plain")
    if not recs:
        return
    m = glmm(pd.DataFrame(recs))
    L += [f"### Mixed-effects logistic regression with intervention condition (lme4) — {R.p.name}", "",
          f"correct ~ plot + failure + condition + (1 | run) + (1 | reader) on the intervention items, each answered "
          f"plain, with a badge, with a companion plot, and with both: {m['n']:,} answers, {m['readers']} readers. "
          f"Random-intercept SD: run {m['random_sd']['run']:.2f}, reader {m['random_sd']['reader']:.2f}; reference "
          f"condition = plain." + ("" if m["converged"] else f" Convergence warning: {m['warnings']}"), ""]
    glmm_table(m, L)
    out[f"{R.p.name}|glmm_condition"] = m


def main(paths):
    runs = [Run(p) for p in paths]
    L, out = ["# Secondary analyses", ""], {}
    for R in runs:
        no_plot(R, L, out)
        over_claim(R, L, out)
        mixed(R, L, out)
    (runs[0].p / "SECONDARY_RESULTS.md").write_text("\n".join(L) + "\n")
    json.dump(out, open(runs[0].p / "secondary_results.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
