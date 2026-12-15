"""Figures 1–9, computed from the result files (no hand-entered numbers).

  python make_figures.py        -> fig1_evidential_map ... fig9_sets_and_readers (.pdf + .png) in this folder

One design system for every figure:
  blue        evidence in the plot (benchmarks B1 / B2 / B1*, rules on exact values)
  navy        the full model state (B0), a reference line
  orange      AI readers (open models); individual readers by label, never by hue
  plum        the frontier reader (Claude Opus 5.5, exploratory)
  grey dotted chance (1/7)
Data source is shown by panels or by marker fill (filled = synthetic, open = real), never by colour. Plot types always
appear in the same order. The three colours pass a colour-vision-deficiency check on all pairs and 3:1 contrast on white.
Titles describe what is shown; the finding goes in the caption. Sizes follow the two-column template: 3.5 in (one column) or 7.16 in (two columns); text 6–7.5 pt, one sans-serif face.
"""
import collections
import json
import pathlib
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = pathlib.Path(__file__).parent
CODE = HERE.parent / "code"
RUNS = CODE / "runs"
sys.path.insert(0, str(CODE))
from score_confirm import CLASSES, Run, auc_of, is_diagnosis_file, reader_vec  # noqa: E402

# ---------------------------------------------------------------- design system
BENCH, B0, READER, CLAUDE = "#257de0", "#0e3d7e", "#e0631f", "#9c2f8f"
INK, INK2, AXIS, GRID, CHANCE = "#191919", "#666666", "#8c8c8c", "#e7e7e7", "#9c9c9c"
MAP = {"identifiable": "#1757ac", "detect-only": "#84b9f3", "blind": "#ececec"}  # ordinal ramp, validated
READER_LIGHT = "#f3b48f"  # tint of READER for a secondary reader series
ORANGES = LinearSegmentedColormap.from_list("readers", ["#fdf0e7", "#f8cfb4", "#f09a66"])  # light: dark text stays readable
BLUES = LinearSegmentedColormap.from_list("bench", ["#eef5fd", "#84b9f3", BENCH, B0])
W1, W2 = 3.5, 7.16  # one / two template columns, inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 5,
    "axes.labelsize": 7, "axes.labelcolor": INK2, "axes.linewidth": 0.5, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "legend.fontsize": 6.5, "legend.frameon": False,
    "pdf.fonttype": 42, "lines.solid_capstyle": "butt"})

FAIL = ["overfitting", "miscalibration", "label_noise", "class_imbalance", "data_leakage", "distribution_shift"]
FLAB = {"healthy": "Healthy", "overfitting": "Overfitting", "miscalibration": "Miscalibration", "label_noise": "Label noise",
        "class_imbalance": "Class imbalance", "data_leakage": "Data leakage", "distribution_shift": "Distribution shift"}
FCOL = {"overfitting": "Over-\nfitting", "miscalibration": "Miscali-\nbration", "label_noise": "Label\nnoise",
        "class_imbalance": "Class\nimbalance", "data_leakage": "Data\nleakage", "distribution_shift": "Distrib.\nshift"}
FSHORT = {"healthy": "Healthy", "overfitting": "Overfit.", "miscalibration": "Miscal.", "label_noise": "Noise",
          "class_imbalance": "Imbal.", "data_leakage": "Leak", "distribution_shift": "Shift"}
SPEC = ["lc_loss", "lc_acc", "rel", "rel_n", "cm", "cm_norm", "roc", "pr", "dist"]  # canonical plot order
PLAB = {"lc_loss": "Loss curves", "lc_acc": "Accuracy curves", "rel": "Reliability diagram", "rel_n": "Reliability + bin sizes",
        "cm": "Confusion matrix", "cm_norm": "Confusion matrix (row %)", "roc": "ROC curve", "pr": "Precision–recall curve",
        "dist": "Score histogram"}
READERS = ["Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-32B-Instruct-AWQ", "InternVL3-8B", "InternVL3-38B-AWQ",
           "llava-onevision-qwen2-7b-ov-hf", "claude-opus-5-5"]  # canonical reader order
RLAB = dict(zip(READERS, ["Qwen2.5-VL 7B", "Qwen2.5-VL 32B", "InternVL3 8B", "InternVL3 38B", "LLaVA-OV 7B", "Claude Opus 5.5"]))


def rid(name):
    """Canonical reader key for a response-file or result name (e.g. 'InternVL3-38B-AWQ_core')."""
    return next(k for k in READERS if name.startswith(k))


def rl(name):
    return RLAB[rid(name)]


def rorder(name):
    return READERS.index(rid(name))


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01, metadata={"CreationDate": None})  # reproducible
    fig.savefig(HERE / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print("wrote", name)


def heading(fig, text, y):
    """Descriptive figure title (what is shown, not the conclusion), left-aligned with the figure."""
    fig.text(0.0, y, text, ha="left", va="bottom", fontsize=8, fontweight="bold")


def chance_line(ax, horizontal=False):
    """Chance level of the 7-state task (1/7), labelled by the caller where there is room."""
    (ax.axhline if horizontal else ax.axvline)(1 / 7, color=CHANCE, ls=(0, (1, 1.5)), lw=0.9, zorder=1)


def clean_heatmap(ax):
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def label_lines(ax, x, ys, names, color, min_gap):
    """Direct labels at the end of lines; labels closer than min_gap are merged into one."""
    order = np.argsort(ys)[::-1]
    groups = []
    for i in order:
        if groups and abs(groups[-1][0][-1] - ys[i]) < min_gap:
            groups[-1][0].append(ys[i])
            groups[-1][1].append(names[i])
        else:
            groups.append(([ys[i]], [names[i]]))
    for yy, nn in groups:
        fam = {n.rsplit(" ", 1)[0] for n in nn}
        txt = (nn[0].rsplit(" ", 1)[0] + " " + " / ".join(n.rsplit(" ", 1)[1] for n in nn)) if len(fam) == 1 else " / ".join(nn)
        ax.text(x, float(np.mean(yy)), " " + txt, va="center", ha="left", fontsize=6, color=color)


# ---------------------------------------------------------------- Figure 1: evidential map
def evidential(R):
    j = R.top
    A, Rc = np.zeros((6, 9)), np.zeros((6, 9))
    for a, f in enumerate(FAIL):
        for b, s in enumerate(SPEC):
            sc, _, ids = R.det_scores(f, j, s)
            A[a, b] = auc_of(sc, R.truth, ids)
            post = R.dia_post(j, s)
            pred = {k: R.classes[int(np.argmax(v))] for k, v in post.items()}
            Rc[a, b] = np.mean([pred[k] == f for k in post if R.truth[k] == f])
    return A, Rc


GLYPH = {"identical in tested pairs": "=", "no difference detected": "≈", "weak signal": "", "revised (B3 detects)": ""}


def fig1(runs):
    review = json.load(open(RUNS / "review_results.json"))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.05), gridspec_kw=dict(wspace=0.06))
    fig.subplots_adjust(left=.165, right=.995, top=.75, bottom=.17)
    for ax, (title, R) in zip(axes, runs):
        A, Rc = evidential(R)
        grade = {(c["failure"], c["plot"]): c["final"] for c in review.get(R.p.name, {}).get("blind", [])}
        for a in range(6):            # columns: failures
            for b in range(9):        # rows: plots
                auc, rec = A[a, b], Rc[a, b]
                lab = "identifiable" if auc >= .7 and rec >= .5 else "detect-only" if auc >= .7 else "blind"
                ax.add_patch(Rectangle((a - .5, b - .5), 1, 1, fc=MAP[lab], ec="white", lw=1.2))
                g = grade.get((FAIL[a], SPEC[b]))
                if g == "revised (B3 detects)":
                    ax.add_patch(Rectangle((a - .44, b - .40), .88, .80, fill=False, ec=B0, lw=1.0))
                near = .695 <= auc < .7  # would round to 0.70 but is below the cutoff: three decimals
                ax.text(a, b, f"{auc:.3f}" if near else f"{auc:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if lab == "identifiable" else INK)
                if g and GLYPH[g]:
                    ax.text(a + .43, b - .36, GLYPH[g], ha="right", va="top", fontsize=6.5, color=INK2)
        ax.set_xlim(-.5, 5.5)
        ax.set_ylim(8.5, -.5)
        ax.set_xticks(range(6), [FCOL[f] for f in FAIL], fontsize=6.3)
        ax.xaxis.tick_top()
        ax.set_yticks(range(9), [PLAB[s] for s in SPEC] if ax is axes[0] else [])
        clean_heatmap(ax)
        n_id = int(((A >= .7) & (Rc >= .5)).sum())
        n_do = int(((A >= .7) & (Rc < .5)).sum())
        n_rev = collections.Counter(grade.values())["revised (B3 detects)"]
        rev = f" (+{n_rev} B3-detectable)" if n_rev else ""
        ax.set_title(f"{title}\n{n_id} identifiable · {n_do} detect-only · {54 - n_id - n_do - n_rev} blind{rev}",
                     fontsize=6.8, fontweight="normal", pad=22, linespacing=1.3)
    handles = [Patch(fc=MAP["identifiable"], label="Identifiable: detects (AUC ≥ 0.70) and diagnoses (recall ≥ 0.50)"),
               Patch(fc=MAP["detect-only"], label="Detect-only: detects, diagnosis recall < 0.50"),
               Patch(fc=MAP["blind"], label="Blind: AUC < 0.70"),
               Patch(fc=MAP["blind"], ec=B0, lw=1.0, label="Blind, but detectable by the stronger benchmark B3"),
               Line2D([], [], ls="", marker="$=$", ms=7, mew=0, color=INK2, label="Blind: plot identical to the healthy twin's"),
               Line2D([], [], ls="", marker="$\\approx$", ms=7, mew=0, color=INK2, label="Blind: no difference detected")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.1), ncol=3, handlelength=1.4,
               columnspacing=1.2, handletextpad=0.5, borderaxespad=0, title="Cells show the benchmark's detection AUC (B1*)",
               title_fontsize=6.5, alignment="left")
    heading(fig, "Evidential Map: Benchmark Detection AUC for Each Failure and Plot Type (Strongest Severity)", y=.965)
    save(fig, "fig1_evidential_map")


# ---------------------------------------------------------------- Figure 2: diagnosis by plot
def h5_readers(R):
    txt = (RUNS / "confirm_synthetic/CONFIRM_RESULTS.md").read_text()
    sec = txt.split(f"## H5 [{R.p.name}]")[1].split("\n## ")[0]
    return [float(x) for x in re.findall(r"reader ([0-9.]+) vs B2", sec)]


def fig2(runs):
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), sharey=True, gridspec_kw=dict(wspace=0.08))
    fig.subplots_adjust(left=.19, right=.99, top=.85, bottom=.16)
    y = np.arange(9)
    for ax, (title, R) in zip(axes, runs):
        d = R.dia[R.top]
        b0 = d["B0"]["balanced_acc"]
        vals = [d[s]["balanced_acc"] for s in SPEC]
        rd = h5_readers(R)
        ax.axvspan(min(rd), max(rd), color=READER, alpha=.35, lw=0, zorder=0)
        ax.barh(y, vals, color=BENCH, height=.62, zorder=2)
        for i, v in enumerate(vals):
            ax.text(v + .008, i, f"{v:.2f}", va="center", fontsize=6, color=INK2)
        ax.axvline(b0, color=B0, lw=1.3, zorder=3)
        ax.text(b0 - .012, -.75, f"Full model state (B0) {b0:.2f}", ha="right", va="bottom", fontsize=6.3, color=B0)
        ax.text(max(rd) + .008, -1.55, f"AI readers {min(rd):.3f}–{max(rd):.3f}", ha="left", va="bottom", fontsize=6.3,
                color=READER)
        ax.text(max(rd) + .008, -.75, "Chance (dotted)", ha="left", va="bottom", fontsize=6, color=INK2)
        chance_line(ax)
        ax.set_xlim(0, .9)
        ax.set_ylim(8.6, -2.0)
        ax.set_yticks(y, [PLAB[s] for s in SPEC])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Balanced diagnosis accuracy, 7 states (benchmark B1, one plot)")
        ax.set_title(title)
    heading(fig, "Diagnosis Accuracy of Each Single Plot, the Full Model State and the AI Readers", y=.95)
    save(fig, "fig2_diagnosis_by_plot")


# ---------------------------------------------------------------- Figure 3: design variants
def fig3():
    txt = (RUNS / "confirm_synthetic/CONFIRM_RESULTS.md").read_text()
    rows = []
    for src in ("confirm_synthetic", "confirm_magic"):
        sec = txt.split(f"## H4 [{src}]")[1].split("\n## ")[0]
        for pat in (r"imbalance detection rel_n − rel: ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]",
                    r"diagnosis rel_n − rel: ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]",
                    r"diagnosis cm_norm − cm: ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]"):
            m = re.search(pat, sec)
            rows.append((src, float(m[1]), float(m[2]), float(m[3])))
    names = ["Imbalance detection,\nbin sizes drawn", "Diagnosis,\nbin sizes drawn", "Diagnosis,\nrow-normalized CM"]
    fig, ax = plt.subplots(figsize=(W1, 1.75))
    fig.subplots_adjust(left=.29, right=.98, top=.86, bottom=.24)
    for src, off, face, lab in (("confirm_synthetic", -.13, BENCH, "Synthetic"),
                                ("confirm_magic", .13, "white", "Real (MagicTelescope)")):
        R_ = [r for r in rows if r[0] == src]
        yy = np.arange(3) + off
        ax.errorbar([r[1] for r in R_], yy, xerr=[[r[1] - r[2] for r in R_], [r[3] - r[1] for r in R_]], fmt="o", ms=4,
                    mfc=face, mec=BENCH, mew=1, color=BENCH, lw=1, capsize=0, label=lab, zorder=3)
    ax.axvline(0, color=AXIS, lw=.7, zorder=1)
    ax.set_yticks(range(3), names, fontsize=6.3)
    ax.set_ylim(2.5, -.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-.12, .42)
    ax.set_xlabel("Change vs. the standard design (95% CI)")
    ax.legend(loc="lower right", handletextpad=.2, borderaxespad=0)
    heading(fig, "Effect of Two Plot Design Variants", y=.94)
    save(fig, "fig3_design_variants")


# ---------------------------------------------------------------- Figure 4: readers under controls
def grab(txt, section, label=None, drop_superseded=False):
    block = txt.split(f"## {section}")[1].split("\n## ")[0]
    rows = [(m[0], float(m[2]), float(m[3])) for m in re.findall(r"- (\S+) \(([^)]*)\): reader ([0-9.]+) vs B2 ([0-9.]+)", block)
            if label is None or m[1] == label]
    if drop_superseded:  # a re-run (e.g. '_describe1500_variants') replaces the run it repeats
        names = {r[0] for r in rows}
        rows = [r for r in rows if not any(n != r[0] and n.endswith("_variants") and n.startswith(r[0].replace("_variants", "_"))
                                           for n in names)]
    return [(rl(n), a, b) for n, a, b in rows]


def fig4():
    txt = (RUNS / "confirm_synthetic/CONFIRM_RESULTS.md").read_text()
    var = (RUNS / "confirm_synthetic/VARIANTS_RESULTS.md").read_text()
    sec2 = json.load(open(RUNS / "confirm_synthetic/secondary_results.json"))
    rows = [("Diagnose the plot", grab(txt, "H5 [confirm_synthetic]")),
            ("+ One example per state", grab(txt, "H7a [confirm_synthetic]", "fewshot")),
            ("+ Plotted values as text", grab(txt, "H7b [confirm_synthetic]", "numbers")),
            ("Reworded question", grab(var, "paraphrase")),
            ("Describe the plot first", grab(var, "describe-first", drop_superseded=True)),
            ("Real data (MagicTelescope)", grab(txt, "H5 [confirm_magic]"))]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=.62))
    fig.subplots_adjust(left=.205, right=.97, top=.86, bottom=.2)
    for y, (lab, R_) in enumerate(rows):
        ax.scatter([r[1] for r in R_], [y] * len(R_), s=16, color=READER, zorder=3, lw=.5, ec="white", alpha=.9)
        ax.scatter([np.mean([r[2] for r in R_])], [y], s=24, marker="D", color=BENCH, zorder=3, lw=0)
    chance_line(ax)
    ax.text(1 / 7, -.85, "Chance", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_yticks(range(len(rows)), [f"{r[0]}  ({len(r[1])}{' readers' if i == 0 else ''})" for i, r in enumerate(rows)])
    ax.set_ylim(len(rows) - .5, -1.1)
    ax.axhline(4.5, color=GRID, lw=.6)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(.05, .55)
    ax.set_xlabel("Balanced diagnosis accuracy, 7 states")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=READER, label="Each AI reader"),
                       Line2D([], [], ls="", marker="D", ms=4, color=BENCH, label="Image benchmark B2, same items")],
              loc="upper left", bbox_to_anchor=(.33, 1.04), borderaxespad=0, handletextpad=.3, ncol=2, columnspacing=1.2)
    ax.set_title("A  Diagnosis Accuracy under Prompt Controls", y=1.06)
    rs = sorted([(rl(k.split("|")[1]), rorder(k.split("|")[1]), v["unchanged"]) for k, v in sec2.items()
                 if k.startswith("confirm_synthetic") and k.endswith("no_plot")], key=lambda r: r[1])
    yb = np.arange(len(rs))
    bx.barh(yb, [r[2] for r in rs], color=READER, height=.6)
    for i, r in enumerate(rs):
        bx.text(r[2] + .012, i, f"{r[2]:.0%}", va="center", fontsize=6, color=INK2)
    bx.set_yticks(yb, [r[0] for r in rs])
    bx.set_ylim(len(rs) - .5, -.6)
    bx.spines["left"].set_visible(False)
    bx.set_xlim(0, .7)
    bx.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    bx.set_xlabel("Answers unchanged\nwhen the plot is hidden")
    bx.set_title("B  Same Answer without the Plot", y=1.06)
    save(fig, "fig4_readers_controls")


# ---------------------------------------------------------------- Figure 5: stereotypes
def fig5(R):
    """Most common answer on HEALTHY plots, per plot type and reader.

    An answer whose highest probability is shared by two or more states names no single state; it is counted as a
    tie, not assigned to whichever tied state comes first in CLASSES. A cell shows the most common answer (share of all
    answered items); when tied answers outnumber it, the cell shows "Tie" and the share of tied answers.
    """
    readers = {k: v for k, v in R.responses("responses_*.jsonl").items() if is_diagnosis_file(k)}
    names = sorted(readers, key=rorder)
    share, top = np.full((9, len(names)), np.nan), [[None] * len(names) for _ in SPEC]
    for i, n in enumerate(names):
        cnt = collections.defaultdict(collections.Counter)
        for r in readers[n]:
            if r.get("task") == "diagnosis" and R.truth.get(r["run_id"]) == "healthy":
                v = reader_vec(r)
                if v is not None:
                    tied = int(np.sum(np.isclose(v, np.max(v)))) > 1
                    cnt[r["spec"]]["tie" if tied else CLASSES[int(np.argmax(v))]] += 1
        for b, s in enumerate(SPEC):
            if cnt[s]:
                a, c = cnt[s].most_common(1)[0]
                share[b, i], top[b][i] = c / sum(cnt[s].values()), a
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    fig.subplots_adjust(left=.31, right=.995, top=.81, bottom=.01)
    for b in range(9):
        for i in range(len(names)):
            if np.isnan(share[b, i]):
                ax.text(i, b, "–", ha="center", va="center", fontsize=6, color=AXIS)
                continue
            if top[b][i] == "tie":  # no single answer: hatched, neutral
                ax.add_patch(Rectangle((i - .5, b - .5), 1, 1, fc="white", ec="#c4c4c4", lw=0, hatch="//////"))
                ax.add_patch(Rectangle((i - .5, b - .5), 1, 1, fill=False, ec="white", lw=1.2))
                ax.text(i, b, f"Tie\n{share[b, i]:.0%}", ha="center", va="center", fontsize=5.6, color=INK2,
                        linespacing=1.1, bbox=dict(fc="white", ec="none", pad=.4))
                continue
            healthy = top[b][i] == "healthy"
            fc = MAP["blind"] if healthy else ORANGES((share[b, i] - .5) / .5)
            ax.add_patch(Rectangle((i - .5, b - .5), 1, 1, fc=fc, ec="white", lw=1.2))
            ax.text(i, b, f"{FSHORT[top[b][i]]}\n{share[b, i]:.0%}", ha="center", va="center", fontsize=5.6,
                    color=INK2 if healthy else INK, linespacing=1.1)
    ax.set_xlim(-.5, len(names) - .5)
    ax.set_ylim(8.5, -.5)
    ax.set_xticks(range(len(names)), [rl(n).replace(" ", "\n", 1) for n in names], fontsize=5.8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(9), [PLAB[s] for s in SPEC], fontsize=6.3)
    clean_heatmap(ax)
    heading(fig, "Most Common Reader Answer on Healthy Models", y=.955)
    save(fig, "fig5_stereotypes")


# ---------------------------------------------------------------- Figure 6: positive control and value probe
def fig6():
    P = json.load(open(RUNS / "positive/positive_results.json"))
    names = sorted({k.split("|")[0] for k in P["positive"]}, key=rorder)
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(W2, 2.0), gridspec_kw=dict(width_ratios=[2.3, 1, 1], wspace=.12))
    fig.subplots_adjust(left=.13, right=.99, top=.78, bottom=.16)
    for i, n in enumerate(names):
        for b, f in enumerate(FAIL):
            c = P["positive"][f"{n}|synthetic"]["cells"][f]
            auc = c["auc"]
            fc = MAP["blind"] if np.isnan(auc) else ORANGES(.1 + .9 * (max(auc, .5) - .5) / .5)
            ax.add_patch(Rectangle((b - .5, i - .5), 1, 1, fc=fc, ec="white", lw=1.2))
            if c.get("passed"):
                ax.add_patch(Rectangle((b - .42, i - .38), .84, .76, fill=False, ec=INK, lw=1.1))
            ax.text(b, i, "–" if np.isnan(auc) else f"{auc:.2f}", ha="center", va="center", fontsize=6, color=INK)
    ax.set_xlim(-.5, 5.5)
    ax.set_ylim(len(names) - .5, -.5)
    ax.set_xticks(range(6), [FCOL[f] + ("†" if f == "label_noise" else "") for f in FAIL], fontsize=6.2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)), [rl(n) for n in names])
    clean_heatmap(ax)
    ax.set_title("A  Detection of Blatant Failures on Their Textbook Plot", y=1.3)
    probe = P["probe"]
    pn = sorted(probe, key=rorder)
    r_read = [float(np.mean([probe[n][f"lc_loss|{q}"]["corr"] for q in ("train_last", "val_last", "val_best")])) for n in pn]
    own = [probe[n].get("lc_loss|overfit_auc", {}).get("own", np.nan) for n in pn]
    true = probe[pn[0]]["lc_loss|overfit_auc"]["true"]
    pos = [names.index(n) for n in pn]
    bx.barh(pos, r_read, color=READER, height=.55)
    for p_, v in zip(pos, r_read):
        bx.text(v + .02, p_, f"{v:.2f}", ha="left", va="center", fontsize=6, color=INK2)
    cx.axvline(true, color=BENCH, lw=1.2)
    cx.text(true, -.62, f"True values {true:.2f}", ha="right", va="bottom", fontsize=6, color=BENCH)
    cx.scatter(own, pos, color=READER, s=18, zorder=3, lw=0)
    for x_ in (bx, cx):
        x_.set_ylim(len(names) - .5, -.5)
        x_.set_yticks(range(len(names)), [])
        x_.spines["left"].set_visible(False)
    bx.set_xlim(0, 1.2)
    bx.set_xticks([0, .5, 1])
    cx.set_xlim(.3, 1)
    bx.set_xlabel("Correlation, read vs. true")
    cx.set_xlabel("Overfitting AUC")
    bx.set_title("B  Loss Values Read\n     from the Plot", y=1.3)
    cx.set_title("C  Overfitting Detected\n     from Own Readings", y=1.3)
    ax.legend(handles=[Patch(fill=False, ec=INK, lw=1.1, label="Detected (AUC ≥ 0.80) and named (≥ 50%)")],
              loc="upper left", bbox_to_anchor=(0, -.02), borderaxespad=0, handlelength=1.4)
    save(fig, "fig6_positive_probe")


# ---------------------------------------------------------------- Figure 7: real-world check
def fig7():
    T = json.load(open(RUNS / "realworld/transfer.json"))
    W = json.load(open(RUNS / "realworld/realworld_results.json"))
    F = RUNS / "realworld/frontier/realworld_results.json"  # frontier reader, added after the confirmatory run
    frontier = json.load(open(F)) if F.exists() else {}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 2.05), gridspec_kw=dict(width_ratios=[.8, 1.25], wspace=.62))
    fig.subplots_adjust(left=.13, right=.98, top=.78, bottom=.18)
    lab = np.array([o["map_label"] != "blind" for o in T])
    real = np.array([o["real_auc"] >= .7 for o in T])
    M = np.array([[(lab & real).sum(), (lab & ~real).sum()], [(~lab & real).sum(), (~lab & ~real).sum()]])
    for a in range(2):
        for b in range(2):
            agree = a == b
            ax.add_patch(Rectangle((b - .5, a - .5), 1, 1, fc=BLUES(.15 + .75 * M[a, b] / M.max()), ec="white", lw=1.5))
            ax.text(b, a, str(M[a, b]), ha="center", va="center", fontsize=9, fontweight="bold" if agree else "normal",
                    color="white" if M[a, b] > M.max() * .55 else INK)
    ax.set_xlim(-.5, 1.5)
    ax.set_ylim(1.5, -.5)
    ax.set_xticks([0, 1], ["Detected on\nreal models", "Not\ndetected"])
    ax.xaxis.tick_top()
    ax.set_yticks([0, 1], ["Map: detectable", "Map: blind"])
    clean_heatmap(ax)
    ax.set_title("A  Evidential Map vs. Real Detection", y=1.3)
    names = sorted(W, key=rorder) + sorted(frontier)
    W = {**W, **frontier}
    det = [np.mean([c["reader_auc"] >= .7 for c in W[n] if not np.isnan(c["reader_auc"])]) for n in names]
    bench = np.mean([o["real_auc"] >= .7 for o in T])
    y = np.arange(len(names))
    bx.barh(y, det, color=[CLAUDE if n in frontier else READER for n in names], height=.58)
    for i, v in enumerate(det):
        bx.text(v + .012, i, f"{v:.0%}", va="center", fontsize=6, color=INK2)
    bx.axvline(bench, color=BENCH, lw=1.2)
    bx.text(bench - .012, -.7, f"Benchmark {bench:.0%}", ha="right", va="bottom", fontsize=6.3, color=BENCH)
    bx.set_yticks(y, [rl(n) + ("\n(exploratory)" if n in frontier else "") for n in names])
    bx.set_ylim(len(names) - .5, -1.0)
    bx.spines["left"].set_visible(False)
    bx.set_xlim(0, 1)
    bx.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    bx.set_xlabel(f"Share of the {len(T)} case–plot pairs where\nthe real failure is detected (AUC ≥ 0.70)")
    bx.set_title("B  Detection of Real Failures by the Readers", y=1.3)
    save(fig, "fig7_realworld")


# ---------------------------------------------------------------- Figure 8: read then reason
def fig8():
    """Read-then-reason vs direct diagnosis on the same synthetic core models."""
    V = json.load(open(RUNS / "confirm_synthetic/rtr_values.json"))
    R = json.load(open(RUNS / "confirm_synthetic/rtr_results.json"))
    specs = [s for s in SPEC if s in ("lc_loss", "rel", "cm", "roc", "dist")]
    core = {json.loads(x)["run_id"] for x in open(RUNS / "confirm_synthetic/responses_InternVL3-8B_extract.jsonl")}

    def bal(y, p):
        return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))
    direct, rtr_acc = collections.defaultdict(list), collections.defaultdict(list)
    for key, val in R.items():
        if key.startswith("syn|"):
            for sp in specs:
                rtr_acc[sp].append(val["per_plot"][sp])
    files = {"InternVL3-38B-AWQ": "InternVL3-38B-AWQ_core", "InternVL3-8B": "InternVL3-8B", "Qwen2.5-VL-32B-Instruct-AWQ":
             "Qwen2.5-VL-32B-Instruct-AWQ", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B-Instruct",
             "llava-onevision-qwen2-7b-ov-hf": "llava-onevision-qwen2-7b-ov-hf"}
    for m, f in files.items():
        rows = [json.loads(x) for x in open(RUNS / f"confirm_synthetic/responses_{f}.jsonl")]
        for sp in specs:
            y, p = [], []
            for r in rows:
                if r.get("task") == "diagnosis" and r["spec"] == sp and r["run_id"] in core:
                    v = reader_vec(r)
                    if v is not None:
                        y.append(CLASSES.index(V[r["run_id"]]["failure"]))
                        p.append(int(np.argmax(v)))
            direct[sp].append(bal(np.array(y), np.array(p)))
    ceil = R["ceiling"]["per_plot"]  # rule on exact values (score_rtr.py), the ceiling in RTR_RESULTS.md
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    fig.subplots_adjust(left=.28, right=.97, top=.84, bottom=.42)
    y = np.arange(len(specs))
    for off, data, col, face, lab in ((-.16, direct, READER_LIGHT, "white", "Readers diagnose directly"),
                                      (.16, rtr_acc, READER, READER, "Readers read values, a rule diagnoses")):  # noqa: E501
        ax.hlines(y + off, [min(data[s]) for s in specs], [max(data[s]) for s in specs], color=col, lw=2.2, zorder=2)
        ax.scatter([np.median(data[s]) for s in specs], y + off, s=20, fc=face, ec=READER, lw=1, zorder=3,
                   label=lab + " (median, range of 5)")
    ax.vlines([ceil[s] for s in specs], y - .34, y + .34, color=BENCH, lw=1.6, zorder=4, label="Rule on exact values (ceiling)")
    chance_line(ax)
    ax.text(1 / 7, -.58, "Chance", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_yticks(y, [PLAB[s] for s in specs])
    ax.set_ylim(len(specs) - .45, -.75)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, .5)
    ax.set_xlabel("Balanced diagnosis accuracy, 7 states")
    ax.legend(loc="upper left", bbox_to_anchor=(-.38, -.36), ncol=1, borderaxespad=0, handletextpad=.3, fontsize=6.2)
    heading(fig, "Direct Diagnosis vs. Reading Values with a Fixed Rule", y=.93)
    save(fig, "fig8_read_then_reason")


# ---------------------------------------------------------------- Figure 9: plot sets and readers
def fig9():
    """(a) What sets of plots carry (multi-plot benchmark). (b) From chance toward the ceiling: separating reading from
    reasoning, combining plots, reader-specific rules, machine-reader designs (same held-out synthetic core models)."""
    import rtr
    from annotate import BASE
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 2.45), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=.3))
    fig.subplots_adjust(left=.075, right=.87, top=.88, bottom=.2)
    b0s = []
    for name, face, ls, lab in (("confirm_synthetic", BENCH, "-", "Synthetic"), ("confirm_magic", "white", "--", "Real")):
        S = json.load(open(RUNS / name / "plotsets.json"))
        b0 = json.load(open(RUNS / name / "results.json"))["diagnosis"][2]["B0"]["balanced_acc"]
        b0s.append(b0)
        groups = [("Best single\nplot", max(r["balanced_acc"] for r in S if len(r["plots"]) == 1)),
                  ("Loss + CM\n+ ROC", [r for r in S if sorted(r["plots"]) == sorted(["lc_loss", "cm", "roc"])][0]["balanced_acc"]),
                  ("Best\npair", max(r["balanced_acc"] for r in S if len(r["plots"]) == 2)),
                  ("All nine", [r for r in S if len(r["plots"]) == 9][0]["balanced_acc"])]
        ax.plot(range(4), [g[1] for g in groups], ls=ls, marker="o", ms=4.5, mfc=face, mec=BENCH, mew=1, color=BENCH, lw=1,
                label=lab, zorder=3)
        ax.axhline(b0, color=B0, lw=.9, ls=ls, zorder=2)
    ax.text(-.15, max(b0s) + .008, f"Full model state (B0): {b0s[0]:.2f} synthetic, {b0s[1]:.2f} real", fontsize=6,
            color=B0, va="bottom")
    ax.set_xticks(range(4), [g[0] for g in groups], fontsize=6.3)
    ax.set_xlim(-.3, 3.3)
    ax.set_ylim(.5, .9)
    ax.set_ylabel("Benchmark balanced accuracy")
    ax.legend(loc="lower right", borderaxespad=0, handlelength=2.2)
    ax.set_title("A  Diagnosis from Sets of Plots (Benchmark)")
    V = json.load(open(RUNS / "confirm_synthetic/rtr_values.json"))
    specs = ("lc_loss", "rel", "cm", "roc", "dist")
    dims = {sp: len(rtr.features(next(iter(V.values()))["values"][sp], sp)) for sp in specs}

    def feats(vals, S):
        out = []
        for sp in S:
            f = rtr.features(vals.get(sp), sp) if vals.get(sp) is not None else None
            out += f if f is not None and not any(np.isnan(f)) else [np.nan] * dims[sp]
        return out

    def bal(y, p):
        return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))
    mk = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", C=.5))  # noqa: E731
    exact = {S: mk().fit(np.array([feats(v["values"], S) for v in V.values() if v["split"] == "train"]),
                         [CLASSES.index(v["failure"]) for v in V.values() if v["split"] == "train"]) for S in (("cm",), ("lc_loss", "cm"), specs)}
    steps = ["Direct\ndiagnosis", "Read → rule\n(conf. matrix)", "Read → rule\n(loss + CM)", "Own-reading\nrule, all five",
             "+ Values printed\non the plot"]
    files = {"InternVL3-38B-AWQ": "InternVL3-38B-AWQ_core", "InternVL3-8B": "InternVL3-8B", "Qwen2.5-VL-32B-Instruct-AWQ": "Qwen2.5-VL-32B-Instruct-AWQ",
             "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B-Instruct", "llava-onevision-qwen2-7b-ov-hf": "llava-onevision-qwen2-7b-ov-hf"}
    ends, labels = [], []
    for m, f in sorted(files.items(), key=lambda kv: rorder(kv[0])):
        O, A = {}, {}
        for line in open(RUNS / f"confirm_synthetic/responses_{m}_extract.jsonl"):
            r = json.loads(line)
            d = rtr.from_reader(r.get("parsed"), r["spec"])
            if d:
                O.setdefault(r["run_id"], {})[r["spec"]] = d
        for line in open(RUNS / f"confirm_synthetic/responses_{m}_ann.jsonl"):
            r = json.loads(line)
            if r["task"] == "extract":
                d = rtr.from_reader(r.get("parsed"), BASE[r["spec"]])
                if d:
                    A.setdefault(r["run_id"], {})[BASE[r["spec"]]] = d
        ks = sorted(O)
        y = np.array([CLASSES.index(V[k]["failure"]) for k in ks])
        dd = {}
        for line in open(RUNS / f"confirm_synthetic/responses_{f}.jsonl"):
            r = json.loads(line)
            if r.get("task") == "diagnosis" and r["spec"] in specs and r["run_id"] in O:
                v = reader_vec(r)
                dd[(r["run_id"], r["spec"])] = int(np.argmax(v)) if v is not None else -1
        dk = list(dd)
        direct = bal(np.array([CLASSES.index(V[k[0]]["failure"]) for k in dk]), np.array([dd[k] for k in dk]))

        def ex(S):
            X = np.array([feats(O[k], S) for k in ks], float)
            return bal(y, exact[S].predict(X))

        def own(src):
            X = np.array([feats(src[k], specs) for k in ks], float)
            p = np.zeros(len(y), int)
            for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
                p[b] = mk().fit(X[a], y[a]).predict(X[b])
            return bal(y, p)
        vals = [direct, ex(("cm",)), ex(("lc_loss", "cm")), own(O), own({k: dict(O[k], **A.get(k, {})) for k in ks})]
        bx.plot(range(5), vals, "o-", ms=3.5, lw=1, color=READER, alpha=.9, zorder=3)
        ends.append(vals[-1])
        labels.append(rl(m))
    ceil = bal(np.array([CLASSES.index(V[k]["failure"]) for k in V if V[k]["split"] == "test"]),
               exact[specs].predict(np.array([feats(V[k]["values"], specs) for k in V if V[k]["split"] == "test"])))
    bx.axhline(ceil, color=BENCH, lw=1.1, ls="--", zorder=2)
    bx.text(-.1, ceil + .012, f"Rule on exact values, all five plots (ceiling) {ceil:.2f}", fontsize=6, color=BENCH, va="bottom")
    chance_line(bx, horizontal=True)
    bx.text(3.95, 1 / 7 - .015, "Chance", fontsize=6, color=INK2, va="top", ha="right")
    label_lines(bx, 4.08, np.array(ends), labels, READER, min_gap=.03)
    bx.set_xticks(range(5), steps, fontsize=6.2)
    bx.set_xlim(-.2, 4.05)
    bx.set_ylim(0, .85)
    bx.set_ylabel("Balanced diagnosis accuracy")
    bx.set_title("B  AI Readers: Direct Diagnosis vs. Reading + Rule")
    save(fig, "fig9_sets_and_readers")


if __name__ == "__main__":
    S, M = Run(RUNS / "confirm_synthetic"), Run(RUNS / "confirm_magic")
    runs = [("Synthetic Data", S), ("Real Data (MagicTelescope)", M)]
    only = set(sys.argv[1:])  # optional: figure numbers to draw, e.g. `python make_figures.py 1 5`
    for k, fn in ((1, lambda: fig1(runs)), (2, lambda: fig2(runs)), (3, fig3), (4, fig4), (5, lambda: fig5(S)), (6, fig6),
                  (7, fig7), (8, fig8), (9, fig9)):
        if not only or str(k) in only:
            fn()
