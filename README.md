# FactorVAE replication

PyTorch implementation of the supplied Duan et al. (AAAI 2022) paper,
*FactorVAE: A Probabilistic Dynamic Factor Model Based on Variational
Autoencoder for Predicting Cross-Sectional Stock Returns*.

This is an independent replication in progress, not the authors' official
implementation. The public repository includes source, tests, and documentation.
The paper PDF, market-data archive, feature caches, virtual environments, and
trained checkpoints are not distributed. To run the data pipeline, provide
`factorvae_data_handoff.zip` as described in [TRAINING.md](TRAINING.md).
The synthetic smoke check and tests run without that archive.

One full seed-42 run has been evaluated over all 487 test days: Rank IC
0.044407 and Rank ICIR 0.575757. This is a single-run result with documented
replication differences, not a completed reproduction of the paper's five-seed
experiments. Our selected scope is three seeds total (42, 0, 1), covering
FactorVAE prediction results only. See [REPLICATION_STATUS.md](REPLICATION_STATUS.md).

## Detailed project handoff

- [SUMMARY.md](SUMMARY.md): project history, scope, data, architecture, results, and limitations.
- [CODEX.md](CODEX.md): operational handoff, live-state checks, file map, commands, and continuation rules.

## Run on Mac or CUDA/Colab

Use Python 3.11 for the local setup. The existing
Python 3.11 / PyTorch 2.2.2 combination works; the default Python 3.13
environment could not resolve a compatible PyTorch wheel. On Mac:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m factorvae.smoke --device auto
```

On Colab, upload this project and run these commands from its directory:

```python
!pip install -r requirements.txt
!python -m pytest -q
!python -m factorvae.smoke --device cuda
```

Choose a GPU runtime for CUDA. `auto` selects CUDA, then Apple MPS, then CPU.
Use `--device cpu` to explicitly run on CPU. The smoke script performs five
synthetic optimization steps; it is not a real-data training pipeline.
The prepared local `.venv311` environment reuses the installed PyTorch;
run `.venv311/bin/python -m pytest -q` there. The full seed-42 run recorded MPS training, with evaluation verified on CPU.
Host checks also confirmed MPS availability, although sandbox checks reported
it unavailable. CUDA execution remains unverified.

## Model interface

```python
from factorvae import FactorVAE, FactorVAEConfig

model = FactorVAE(FactorVAEConfig(input_size=20))
# x: finite float tensor [N stocks, T sessions, C features], one forecast day
# y: float tensor [N stocks], NaN for unavailable labels
losses = model.loss(x, y)
losses["loss"].backward()
distribution = model(x)  # history-only; no future returns accepted
expected_return = distribution.loc
return_std = distribution.scale
```

The model implements the linear/LeakyReLU projection and GRU (Eq. 4),
stock-normalized portfolio encoder (Eqs. 6–8), Gaussian alpha and linear beta
decoder (Eqs. 9–12), independent rectified-cosine attention heads (Eqs. 14–16),
and posterior-to-prior KL loss (Eq. 17). The loss uses the analytic marginal
Gaussian reconstruction distribution from Eq. 12, averages NLL over observed
stocks, and sums KL across factors. It does not sample factors during loss
evaluation. Return distributions are marginal: shared factors imply cross-stock
covariance, so independent draws from the returned Normal are not joint
portfolio scenarios.

Each daily cross-section can contain a different number of stocks. Missing
labels are excluded from posterior portfolio weights and NLL, while every
eligible stock remains in the prior. Do not mini-batch along the stock axis:
that changes portfolio pooling and market attention. The model rejects all-missing training days, and the trainer skips them.

## Replication choices and remaining work

The paper specifies 20 selected Alpha158 features and a 20-session window.
The pipeline now uses the selected list from Qlib's official GRU configuration;
the authors' exact revision and training settings remain unverified.
Configurable starting assumptions are H=64, K=10, M=20,
one GRU layer, LeakyReLU slope 0.01, and KL weight 1. The prior distribution
MLP is shared across attention heads; each head has separate key/value weights
and a learned query. These are implementation choices, not verified author
hyperparameters. A 1e-5 standard-deviation floor and uniform fallback when
all cosine scores are nonpositive stabilize undefined or degenerate cases.

The supplied `factorvae_data_handoff.zip` already contains bars, split indices,
calendar, holdout cohorts, and CSI300 data. Its handoff has been reviewed;
the archive has not been changed. It uses the paper's t+1 to t+2 close return.
Feature construction, training-only robust scaling, daily batches, checkpoint
selection, early stopping, and Rank IC/ICIR evaluation are implemented.
See [TRAINING.md](TRAINING.md) for Mac/Colab commands, feature provenance,
missing-history policy, holdout experiments, and replication differences.
Backtesting and full paper-result reproduction have not been performed.

Both Mac and CUDA training paths are supported by the model and smoke script.
Author source code, a supplement, or confirmed feature/hyperparameter settings
would improve fidelity; they are not needed to continue with documented choices.
