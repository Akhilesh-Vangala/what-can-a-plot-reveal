"""Score the frontier reader (Claude Opus 5.5) with the same functions as the open readers, on the same items.

  python score_frontier.py   -> runs/FRONTIER_RESULTS.md (+ frontier_results.json), runs/realworld/frontier/REALWORLD_RESULTS.md

Exploratory: the reader was added after the confirmatory run, so it is not part of any hypothesis test or Holm family.
Answers are read from runs/<run>/frontier/ (claude_read.py). For each data source: 7-way balanced accuracy against the
image benchmark B2 on the same strongest-level items (score_confirm.reader_vs_b2), next to the five open readers; the
plot-type stereotype on healthy models (score_confirm.h6); healthy vs failing and two-plot forced choice
(score_review.task_part); and the real-world cases (score_realworld.main).
"""
import json
import pathlib

import score_realworld
import score_review
from score_confirm import Run, h6, is_diagnosis_file, reader_vs_b2

RUNS = pathlib.Path(__file__).parent / "runs"
MODEL = "claude-opus-5-5"


class Routed:
    """A run folder whose reader answers (and, for the real-world scorer, its outputs) live in frontier/."""

    def __init__(self, run, prefixes):
        self.run, self.prefixes, self.name, self.parent = run, prefixes, run.name, run.parent

    def __truediv__(self, name):
        return (self.run / "frontier" if name.startswith(self.prefixes) else self.run) / name

    def glob(self, pattern):
        return (self.run / "frontier").glob(pattern)


def main():
    L = ["# Frontier reader: Claude Opus 5.5 (exploratory)", "",
         "Same held-out items, prompts and scoring as the five open readers. Differences by necessity: the model always "
         "reasons briefly before answering (effort \"low\") and takes no temperature setting. Added after the "
         "confirmatory run: not part of any hypothesis test.", ""]
    js = {}
    for name in ("confirm_synthetic", "confirm_magic"):
        R = Run(RUNS / name)
        fr = {MODEL: [json.loads(x) for x in open(RUNS / name / "frontier" / f"responses_{MODEL}_core.jsonl")]}
        open_readers = {k: v for k, v in R.responses("responses_*.jsonl").items() if is_diagnosis_file(k)}
        L += [f"## {name}", "", "### 7-way diagnosis (balanced accuracy, chance 0.14) vs the image benchmark B2", ""]
        _, rows = reader_vs_b2(R, {**open_readers, **fr}, "core")
        L += [f"- {x}" for x in rows] + ["", "### Plot-type stereotype (healthy models)", ""]
        _, rows = h6(R, fr)
        L += [f"- {x}" for x in rows] + [""]
        score_review.READERS = [MODEL]
        R.p = Routed(RUNS / name, ("responses_",))
        js[name] = score_review.task_part(R, L)
    rw = Routed(RUNS / "realworld", ("responses_", "REALWORLD_RESULTS", "realworld_results"))
    score_realworld.main(rw)
    L += ["## Real-world cases", "", "Per case and plot: `realworld/frontier/REALWORLD_RESULTS.md`.", ""]
    L += [x for x in (RUNS / "realworld" / "frontier" / "REALWORLD_RESULTS.md").read_text().splitlines()
          if x.startswith("**Summary")]
    (RUNS / "FRONTIER_RESULTS.md").write_text("\n".join(L) + "\n")
    json.dump(js, open(RUNS / "frontier_results.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
