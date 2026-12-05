# Codex continuation handoff

Updated December 5, 2026 (America/New_York). Read [SUMMARY.md](SUMMARY.md)
for the full project narrative, methodology, results, and limitations.
This is an ordinary handoff document, not a claim that this filename is
automatically loaded by every agent. Current user instructions take precedence.

## Current task and scope

Finish a **three-seed partial replication of FactorVAE prediction results**.
Use completed seed 42 plus seeds 0 and 1. The user explicitly reduced the
original five-seed plan. Do not restart seeds 2 or 3, expand into portfolio
backtests, tune based on test performance, or change the frozen model to
improve published numbers without a new instruction.

The user requested code/results/documentation be pushed to the public GitHub
repository. Keep raw data, paper PDF, predictions, checkpoints, environments,
secrets and local configuration outside Git, as established in `.gitignore`.
They prefer training in separate terminal processes, not an unattended
replacement of the stopped queue. Do not launch duplicate jobs.

## Current local state: inspect again before acting

- Repository: `https://github.com/arshdeep11112000/factorvae-replication`, branch `main`.
- Local workspace: `/Users/apple/Desktop/deep_learning`.
- Python: `.venv311/bin/python`; shell: zsh.
- Seed 42 is complete and audited; best epoch 11 of 16.
- Live process inspection confirmed both seed 0 and seed 1 terminal trainers
  running on MPS. Do not restart either. At the file inspection for this
  handoff, both directories contained only `config.json`, with no completed
  epoch history or final test result. This can change while documents are read.
- Old queue `runs/remaining_seeds/status.json` is marked stopped. It is not
  the status source for independently launched terminal jobs.
- Earlier interrupted seed 0 is preserved at
  `runs/interrupted/full_seed0_20261205T154153Z`; never count it as a result.
- `reports/three_seed_results.json` is the final expected output, not yet
  present when this handoff was written.

Check the selected run's `history.json`, terminal output and live process
command before deciding whether it failed or completed. The trainer writes
history only after an epoch and validation finish; absence during epoch one
is expected. A best checkpoint alone does not establish full early stopping.
Completion means reaching the epoch limit or patience rule, followed by a
successful test evaluation.

## File map

| File | Responsibility |
| --- | --- |
| `factorvae/model.py` | Configuration, Gaussian heads, GRU, posterior, prior attention, decoder, loss |
| `factorvae/features.py` | Ordered selected Alpha158 features, strict windows, robust normalization |
| `factorvae/prepare.py` | Archive extraction, cache construction, full-window verification, training-only scaler, manifest |
| `factorvae/data.py` | Disk-backed complete daily stock batches with aligned 20-session histories |
| `factorvae/train.py` | Seeding, Adam, epoch loop, validation selection, best checkpoint, early stopping |
| `factorvae/evaluate.py` | Trusted local checkpoint loading, cache consistency, full predictions, metrics |
| `factorvae/metrics.py` | Spearman daily IC and unannualized ICIR |
| `factorvae/smoke.py` | Synthetic optimization check and automatic device choice |
| `scripts/run_seed_terminal.py` | One seed (0 or 1), same reference settings, then CPU test evaluation |
| `scripts/run_remaining_seeds.py` | Optional sequential seeds 0/1, status/logs, and standalone aggregation |
| `scripts/audit_full_run.py` | Independent verification of seed-42 saved predictions and provenance |
| `tests/test_model.py` | Model invariants, label masking and numerical tests |
| `tests/test_pipeline.py` | Feature formulas/causality, gaps, scaler isolation, cache/holdout tests |
| `tests/test_seed_runner.py` | Three-seed aggregation and partial-run rejection |
| `reports/full_seed42.json` | Exact checked seed-42 aggregates and paper reference values |
| `TRAINING.md` | Run commands and preprocessing decisions |
| `REPLICATION_STATUS.md` | Completed experiment, paper comparison and reduced remaining scope |
| `SUMMARY.md` | Detailed project history and facts |
| `CODEX.md` | This operational handoff |

## Local artifacts (ignored by Git)

- `factorvae_data_handoff.zip`: supplied raw-data handoff.
- Paper PDF whose filename begins `2022_FactorVAE_`.
- `data/factorvae_data/`: extracted bars, calendar, split files, holdouts,
  CSI300 membership, coverage metadata and original rebuild script.
- `data/features20/`: normalized `features.npy`, `valid_bars.npy`, split files,
  `sessions.parquet`, `scaler.json`, `manifest.json`.
- `runs/full_seed42/`: `config.json`, `history.json`, `best.pt`,
  `best_validation_daily.csv`.
- `runs/full_seed42_test/`: test predictions, daily CSV and metrics JSON.
- `runs/full_seed42_validation_cpu/`: independent reload evaluation.
- `runs/full_seed0/` and `runs/full_seed1/`: additional training outputs.
- `runs/full_seed0_test/` and `runs/full_seed1_test/`: expected successful
  evaluation outputs; may not exist until training finishes.
- `runs/remaining_seeds*`: stopped four-seed queue metadata and logs.
- `runs/remaining_two_seeds/`: only created if the optional sequential
  two-seed launcher is explicitly used. Not needed for terminal runs.
- `.venv311/`: working local environment; `.venv/` is the earlier environment
  whose default Python/PyTorch compatibility was problematic.

Reference cache manifest SHA-256:
`2e3178db8bd51dcfe0fb5b0b735beca13a4f15cdae9cbd2e18b8fe5359a8abbd`.

Seed-42 best-checkpoint SHA-256:
`2007e167e418a9fc0d29e1918c20e84a19330621a8b5fa5b79cdfe3b2225aae3`.

Treat JSON and actual hashes as authoritative if a copied summary differs.

## Next actions

1. Inspect seed 0 and seed 1 processes and outputs. Leave active jobs alone.
2. When each completes, verify its evaluation produced `metrics.json` and
   predictions for the full test split. A wrapper evaluates automatically.
3. If training completed but evaluation failed, use a fresh output directory
   or preserve the incomplete one before running only evaluation. Do not
   rerun full training merely because evaluation failed.
4. Run the standalone aggregation command below. Confirm it includes exactly
   seeds 42, 0, 1, full runs, identical settings/source/cache, and finite metrics.
5. Independently check each new prediction universe/label alignment and daily
   ranking calculation, following the seed-42 audit's approach. The existing
   audit script is hard-coded to seed 42, not a general new-seed verifier.
6. Update the final three-seed report and documentation with means, spread,
   individual runs, paper comparison, and known deviations. Keep population
   versus sample standard deviation explicit.
7. Commit/push aggregate results and updated documentation; leave large local
   artifacts ignored. Do not claim the full paper or five-seed protocol is done.

## Commands

All commands run from the project root. These are instructions, not permission
to duplicate currently active processes.

Inspect progress without loading a checkpoint:

```sh
git status --short
ls runs/full_seed0 runs/full_seed1
cat runs/full_seed0/history.json
cat runs/full_seed1/history.json
ps -axo pid,ppid,command | rg '[f]actorvae.train|[r]un_seed_terminal|[r]un_remaining_seeds'
```

The history files may legitimately be absent before epoch one finishes.

Only if the corresponding seed is not running and its output directory does
not exist, start one command per terminal tab:

```sh
caffeinate -i .venv311/bin/python scripts/run_seed_terminal.py 0
caffeinate -i .venv311/bin/python scripts/run_seed_terminal.py 1
```

The wrappers inherit settings from `runs/full_seed42/config.json`, verify
source/cache hashes, use MPS for training, and use CPU for test evaluation.
They reject existing outputs. The scripts must be invoked by path from the
project environment; their sibling imports assume that invocation style.

Aggregate after both terminal jobs finish:

```sh
.venv311/bin/python scripts/run_remaining_seeds.py --aggregate-only
```

Expected report: `reports/three_seed_results.json`. Existing reports are not
overwritten. The aggregation checks configuration, seed, full-run flags,
checkpoint hashes, metric finiteness, and test/non-holdout selection. It
reports `mean`, population `std`, and `sample_std` for IC and ICIR.
It does not independently rerank predictions or detect every possible
truncation; check test coverage as part of the final audit.

Optional sequential alternative, only if neither terminal run is active and
no conflicting output directories exist:

```sh
.venv311/bin/python scripts/run_remaining_seeds.py --dry-run
caffeinate -i .venv311/bin/python scripts/run_remaining_seeds.py
```

Do not run both modes. Sequential mode fails if `runs/remaining_two_seeds`
already exists. There is no resume mode; inspect/preserve incomplete artifacts
rather than deleting them blindly.

Single checkpoint evaluation example (requires a fresh output directory):

```sh
.venv311/bin/python -m factorvae.evaluate \
  --checkpoint runs/full_seed0/best.pt \
  --output runs/full_seed0_test --split test --device cpu
```

Audit the completed reference run:

```sh
.venv311/bin/python scripts/audit_full_run.py
```

That audit rewrites `reports/full_seed42.json` from local evidence. It needs
both the test and CPU-validation artifacts. The historical `remaining` list
in that JSON includes broader paper experiments; the current user-selected
scope in this document and `REPLICATION_STATUS.md` excludes them.

Validation after relevant code changes:

```sh
.venv311/bin/python -m pytest -q
.venv311/bin/python -m factorvae.smoke --device cpu
git diff --check
```

The last executed suite had 16 passing tests. Documentation-only changes
need link/fact/diff checks rather than another long model run.

## Reproducibility and scientific constraints

- Freeze model/training/features code while completing the three-seed study.
  Wrappers compare every `factorvae/*.py` hash recorded by seed 42, so even
  innocuous edits to those files can intentionally block continuation.
- Do not bypass a hash mismatch. Identify whether behavior changed; use a
  separately named experiment if a different implementation is intended.
- Labels are raw t+1-to-t+2 close returns. Keep the historical prediction
  universe independent of future label availability.
- Only training data fit preprocessing; no test-based hyperparameter or
  checkpoint selection. Test results are already observed and must be disclosed.
- Full daily cross-sections are necessary; shrinking stock batches for memory
  reasons changes the method rather than merely execution speed.
- Configuration uses H=64, K=10, M=20, KL=1, Adam lr=2e-4, clip=1, max epochs=30,
  patience=5, threads=2. Only random seed changes for the additional runs.
- MPS/CPU floating-point differences are expected at small scale. Seed-42
  validation reload differed by ~2.2e-8 in Rank IC, not exactly zero.
- The saved Normal describes stock marginal returns, not a full multivariate
  portfolio return distribution.
- State the three-seed scope, universe differences, strict rolling windows,
  inferred feature list, unverified author settings, and likelihood assumption
  in final reporting. Do not equate a similar ICIR with complete replication.

## Runtime and failure handling

One MPS device is shared by concurrent processes. Monitor actual throughput
and memory rather than promising a proportional speedup. The earlier later-
epoch median was ~14 minutes; it is a rough sequential estimate, not a
benchmark for two simultaneous jobs. Keep the Mac powered with the lid open.

`caffeinate -i` prevents idle sleep only. Ctrl+C in a terminal interrupts its
job. If asked to stop a background queue, inspect its process group and children
before signaling; never use broad commands that kill unrelated Python jobs.
Mark manual status as stopped only after verifying termination. Preserve
unfinished outputs under `runs/interrupted/` with unique names.

The trainer does not persist a resumable latest state. A saved best checkpoint
is intended for evaluation, not exact mid-run continuation. If interrupted,
report what completed and distinguish a restarted run from a resumed one.

Sandboxed MPS/network/process checks can fail while host checks succeed.
Earlier `gh auth status` initially appeared invalid under restricted network
access, but worked on the host. Do not expose tokens, modify global credentials,
or conclude authentication is invalid without checking the actual failure.
Use the execution environment's normal escalation mechanism when required.
Writes to `.git` may require that same approval mechanism.

## Git publishing checklist

1. Inspect `git status`, diff, and intended paths. Preserve unrelated edits.
2. Never stage `data/`, `runs/`, ZIP/PDF files, virtual environments, credentials,
   raw predictions or checkpoints. The project intentionally publishes source
   and aggregate reports only.
3. Keep documentation links relative for GitHub and distinguish local artifacts
   from files included in a clone. There is no added repository license.
4. Run checks appropriate to changes, stage specific files, commit, and push
   `main` to the existing `origin`. Do not force-push.
5. Verify the remote push succeeded and report its commit. User has requested
   publication of this handoff; do not silently publish raw data under that request.

## References for further context

- [Project summary](SUMMARY.md)
- [Training commands and definitions](TRAINING.md)
- [Replication status and comparison](REPLICATION_STATUS.md)
- [Exact seed-42 metrics](reports/full_seed42.json)
- [Repository overview](README.md)

The current deliverable is intentionally smaller than reproducing Tables 1–3
and Figure 6 in full. Complete the agreed three-seed prediction study first.
