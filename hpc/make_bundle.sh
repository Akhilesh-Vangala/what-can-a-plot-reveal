#!/bin/bash
# Build the single upload for the cluster: visml_bundle.zip (all code + all job scripts + VERSION stamp).
#   bash hpc/make_bundle.sh   -> visml_bundle.zip (repo root; not tracked)
#   PY=/path/to/python bash hpc/make_bundle.sh   to choose the interpreter (default python3)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CODE_FILES="code/run_study.py code/interventions.py code/make_positive.py code/rw_transfer.py code/score_confirm.py
  code/rtr.py code/rtr_prepare.py code/annotate.py code/prepare_sets_annotated.py code/review_prepare.py code/make_dataset.py"
HPC_FILES="hpc/vlm_read.py hpc/b2_resnet.py hpc/b3_convnext.py"
$PY hpc/make_jobs.py
for f in hpc/*.sbatch hpc/run_stage.sh; do bash -n "$f"; done
$PY -m py_compile $CODE_FILES $HPC_FILES code/plotreveal/*.py
STAGE=$(mktemp -d)
cp -R code/plotreveal $CODE_FILES "$STAGE/"
mkdir "$STAGE/hpc" && cp hpc/*.sbatch hpc/run_stage.sh $HPC_FILES "$STAGE/hpc/"
find "$STAGE" -name "__pycache__" -prune -exec rm -rf {} +
HASH=$(cd "$STAGE" && find . -type f | sort | xargs cat | shasum | cut -c1-8)
echo "$(date +%Y-%m-%d_%H%M)-$HASH" > "$STAGE/VERSION"
rm -f visml_bundle.zip && (cd "$STAGE" && zip -rq "$OLDPWD/visml_bundle.zip" .)
rm -rf "$STAGE"
echo "built visml_bundle.zip — VERSION $(unzip -p visml_bundle.zip VERSION)"
unzip -l visml_bundle.zip | tail -n +4 | awk '{print $4}' | grep -v "^$" | head -40
