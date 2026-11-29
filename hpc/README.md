# Cluster jobs (Slurm + Singularity/Apptainer)

The GPU parts of the study run on a Slurm cluster: the open vision-language readers (vLLM) and the image benchmarks
B2 (ResNet-18) and B3 (ConvNeXt-Tiny). Everything else runs on a CPU and is re-scored locally from the stored results.

| Run | Hardware | Software |
|---|---|---|
| Confirmatory study and the remaining reader tasks (2026-10-12 to 2026-11-14) | 48-CPU nodes; 1 × A100 40 GB per GPU job | Singularity overlay with Miniforge; vLLM environment from `setup_vllm.sh` |
| Added real-world cases, prompt variants, 40-item re-read check (2026-11-28/29) | 1 × L40S 48 GB per GPU job | vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2 (recorded at install time; `setup_vllm.sh` installs the latest vLLM and prints its version) |

## Workflow
1. `bash hpc/make_bundle.sh` → `visml_bundle.zip`: the code the cluster jobs run, all job scripts (generated from
   one template by `make_jobs.py`) and a VERSION stamp.
2. Copy `visml_bundle.zip` to `~/visml_hpc` on the cluster.
3. `unzip -oq ~/visml_hpc/visml_bundle.zip -d $SCRATCH/visml/code && bash $SCRATCH/visml/code/hpc/run_stage.sh <stage>`
4. Copy the stage's outputs (reader answers `responses_*.jsonl`, benchmark results) back into `code/runs/<run>/` and
   score locally (see the main README).

One-time environment on the cluster: `setup_env.sh` (Singularity overlay with Miniforge and the project's Python
packages) and `setup_vllm.sh` (a Python 3.12 + vLLM environment in the same overlay, for the readers). The container
image and overlay paths at the top of these scripts are site-specific; adjust them for another cluster.

## Configuration

Set these when running `make_bundle.sh` (defaults: the partitions of the confirmatory run, the cluster's default
account):

| Variable | Meaning | Example |
|---|---|---|
| `VISML_ACCOUNT` | Slurm account | `my_project` |
| `VISML_CPU_PARTITION` | partition for CPU jobs | `cs` |
| `VISML_GPU_PARTITION` | partition for GPU jobs | `l40s_public` |
| `VISML_GPU_GRES` | GPU request | `gpu:l40s:1` |

If Apptainer refuses a writable overlay during setup ("upper dir ... not writable"), run the setup scripts with
`VISML_RW_FLAGS=--fakeroot`. Jobs mount the overlay read-only.

## Stages

| Stage | What it runs |
|---|---|
| `check` | inputs and queue |
| `confirm` | the confirmatory study: both data sources, benchmarks, readers (all five on simulated data, three on MagicTelescope; the other two in `finish_real`), controls, interventions (chained jobs) |
| `interventions [RUN]` | evidence badges and companion views, benchmark and readers |
| `positive` | positive control (blatant failures) and value-reading probe |
| `realworld` | real-world check: transfer of the evidential map, five readers |
| `realworld_more` | added real-world cases: transfer of the map (counts and proportions), five readers on the unanswered items (7-way diagnosis and value extraction) |
| `variants` | prompt variants (paraphrase, describe-first) on the confirmatory synthetic items, the three control readers. Qwen2.5-VL-32B's describe-first items were re-run with `VISML_DESCRIBE_MAX_TOKENS=1500` and tag `describe1500` |
| `rtr` | read-then-reason: value extraction by the readers, fixed-rule diagnosis |
| `sets_annotated` | values-printed designs for the readers; multi-plot benchmark |
| `review` | kernel two-sample tests, stronger image benchmark B3 (both runs), binary and 2AFC reader tasks (synthetic) |
| `review_real` | binary and 2AFC reader tasks on the real-data run |
| `finish_real` | real-data run: 7-way task for LLaVA-OV-7B and InternVL3-38B, binary and 2AFC for InternVL3-38B |
| `dataset` | public plot dataset: one zip per confirmatory run (`code/make_dataset.py`) |

## Job design
- Every job runs code only from the unpacked bundle and prints its VERSION.
- Every job checks its inputs before starting; the launcher refuses to submit when an input is missing or a result
  would be overwritten.
- `set -o pipefail` and an explicit exit code, so a failed step is never reported as completed; dependent jobs are
  cancelled on failure (`--kill-on-invalid-dep=yes`).
- Jobs requeue if a node fails and resume from the answers already written.
