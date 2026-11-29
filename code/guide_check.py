"""Does the plot guide's advice hold on real failures? A check of its recommendations without participants.

  python guide_check.py   -> runs/realworld/GUIDE_CHECK.md (+ guide_check.json)

For each verified real-world case (realworld.py) the guide (plot_guide.py, built from the synthetic and MagicTelescope
maps only) makes three kinds of claims, checked here on the real models' plots:
  recommended   the guide's best plot for the failure (or, if no plot diagnoses it, the strongest detector)
  cannot show   plots the guide lists as unable to show the failure
  dashboard     the usual dashboard (loss curves, confusion matrix, ROC) - what a practitioner who skips the guide looks at
Evidence on real plots is the mark-table benchmark B1 trained on synthetic models and applied unchanged (rw_transfer.py):
detects = AUC >= 0.70 (failure vs. healthy controls on the same data); names = share of failing models whose 7-way
prediction is the planted failure (>= 0.50 counts as naming it). The proportion-based variant (count marks turned into
shares, so test-set size cannot drive detection) is reported as a check. AI readers: how many of the five name the
planted failure in >= 50% of failing models while raising it on <= 25% of controls (score_realworld.py).
"""
import json
import pathlib

from plot_guide import DASHBOARD, NAMES, load

RUNS = pathlib.Path(__file__).parent / "runs"
RW = RUNS / "realworld"
DET, NAME, FA = 0.70, 0.50, 0.25


def recommended(f, guide, cs, cm):
    g = guide[f]
    if g["diagnoses"]:
        return g["diagnoses"][0][0], "diagnoses"
    p = max(g["detects"], key=lambda p: min(cs[(f, p)]["detect"], cm[(f, p)]["detect"]))
    return p, "detects only"


def main():
    guide = json.load(open(RUNS / "plot_guide.json"))
    (_, cs), (_, cm) = load("confirm_synthetic"), load("confirm_magic")
    T = {(r["case"], r["spec"]): r for r in json.load(open(RW / "transfer.json"))}
    P = {(r["case"], r["spec"]): r for r in json.load(open(RW / "transfer_prop.json"))}
    R = json.load(open(RW / "realworld_results.json"))
    readers = {}
    for name, rows in R.items():
        for r in rows:
            ok = r["planted"] >= NAME and r["false_alarm"] <= FA
            readers.setdefault((r["case"], r["spec"]), 0)
            readers[(r["case"], r["spec"])] += ok
    cases = list(dict.fromkeys(c for c, _ in T))
    out = []
    for c in cases:
        f = next(r["failure"] for (k, _), r in T.items() if k == c)
        rec, kind = recommended(f, guide, cs, cm)
        cant = [p for p, _ in guide[f]["cannot_show"]]

        def ev(p, src=T):
            r = src[(c, p)]
            return dict(plot=p, auc=round(r["real_auc"], 3), names=round(r["real_names_planted"], 3))
        out.append(dict(case=c, failure=f, kind=kind, recommended=ev(rec), recommended_prop=ev(rec, P),
                        readers_on_recommended=readers.get((c, rec), 0),
                        cannot_show=[ev(p) for p in cant], dashboard=[ev(p) for p in DASHBOARD]))

    def hit(e):
        return e["auc"] >= DET and e["names"] >= NAME

    diag = [o for o in out if o["kind"] == "diagnoses"]
    n_datasets = len({json.load(open(RW / "cases.json"))[o["case"]]["dataset"] for o in out})
    n_rec = sum(hit(o["recommended"]) for o in diag)
    n_rec_p = sum(hit(o["recommended_prop"]) for o in diag)
    cant = [e for o in out for e in o["cannot_show"]]
    n_cant_named = sum(e["names"] >= NAME for e in cant)
    n_cant_det = sum(e["auc"] >= DET for e in cant)
    n_dash = sum(any(hit(e) for e in o["dashboard"]) for o in diag)

    def fmt(e):
        return f"{NAMES[e['plot']]}: AUC {e['auc']:.2f}, names {e['names']:.0%}"
    L = ["# Does the plot guide hold on real failures?", "",
         "The guide is built from synthetic and MagicTelescope models only. Here its advice is "
         f"checked on the {len(out)} verified real-world failures ({n_datasets} datasets), with the synthetic-trained benchmark "
         "applied unchanged to the real plots (see `guide_check.py`). No participants; this is a check of the "
         "recommendations, not of how people use them.", "",
         "## Summary", "",
         f"- **Recommended plot:** for the {len(diag)} cases whose failure has a diagnosing plot, the recommended plot "
         f"detects the real failure and names it in {n_rec} of {len(diag)} (proportion-based marks: {n_rec_p} of "
         f"{len(diag)}).",
         f"- **\"Cannot show\" plots:** {n_cant_named} of {len(cant)} case-plot pairs name the real failure; "
         f"{n_cant_det} of {len(cant)} still detect that something differs (the real mechanisms are compound, "
         "e.g. oversampling also changes the loss curves), but never which failure.",
         f"- **Usual dashboard** (loss curves + confusion matrix + ROC): detects and names the failure in {n_dash} of "
         f"{len(diag)} of the same cases. The guide predicts that the dashboard misses only miscalibration; on the "
         f"{len(out) - len(diag)} real miscalibration cases it names it in "
         f"{sum(any(e['names'] >= NAME for e in o['dashboard']) for o in out if o['kind'] != 'diagnoses')} of "
         f"{len(out) - len(diag)}, although it shows that something changed (oversampling also moves predicted "
         "classes).",
         "- Miscalibration has no diagnosing plot in the guide; the guide points to the strongest detector instead "
         "(judged on detection only in the table).", "",
         "## Per case", "",
         "| case | failure | guide recommends | holds? | AI readers that name it (of 5) | usual dashboard, best plot |",
         "|---|---|---|---|---|---|"]
    for o in out:
        r = o["recommended"]
        holds = ("yes" if hit(r) else "no") if o["kind"] == "diagnoses" else ("detects" if r["auc"] >= DET else "no")
        best = max(o["dashboard"], key=lambda e: (e["names"], e["auc"]))
        L.append(f"| {o['case']} | {o['failure'].replace('_', ' ')} | {fmt(r)}"
                 f"{'' if o['kind'] == 'diagnoses' else ' (detector)'} | {holds} | {o['readers_on_recommended']} | "
                 f"{fmt(best)} |")
    L += ["", "## \"Cannot show\" plots on real failures", "",
          "| case | plot | AUC | names |", "|---|---|---|---|"]
    for o in out:
        for e in o["cannot_show"]:
            L.append(f"| {o['case']} | {NAMES[e['plot']]} | {e['auc']:.2f} | {e['names']:.0%} |")
    (RW / "GUIDE_CHECK.md").write_text("\n".join(L) + "\n")
    json.dump(out, open(RW / "guide_check.json", "w"), indent=1)
    print("\n".join(L[:16]))
    print("\n".join(L[16:16 + len(out) + 2]))


if __name__ == "__main__":
    main()
