# Integral-Geometric Separability Index (IGSI)

Reproducibility package for the manuscript *"Integral-Geometric Separability: A
Monotone-Invariant, Imbalance-Robust Measure of Class Separability"* (under
review).

IGSI is a model-free, threshold-free class-separability measure built from the
Cauchy-Crofton principle of integral geometry: a high-dimensional separability
signal is recovered by averaging a one-dimensional overlap statistic over many
random copula (rank) projections. This repository contains the code, data, and
generated results needed to reproduce every table and figure in the paper.

> Note for double-anonymized review: this README contains no author information.
> If you need an anonymous link for submission, upload this repository to
> https://anonymous.4open.science and cite the anonymized URL it returns.

## Repository layout

```
.
├── data/                       public datasets (see "Data" below)
├── notebooks/                  five self-contained analysis notebooks
│   ├── 01_data_prep.ipynb
│   ├── 02_predictive_validity.ipynb
│   ├── 03_imbalance_robustness.ipynb
│   ├── 04_monotone_invariance.ipynb
│   ├── 05_overlap_vs_wasserstein.ipynb
│   └── _src/                   plain-text sources, the notebook builder,
│                               and the additional revision experiments
├── results/
│   ├── figures/                greyscale PNG + PDF, 600 dpi
│   └── tables/                 CSV result tables
├── requirements.txt
└── LICENSE
```

Each notebook is a single self-contained code cell (imports, data loaders, the
IGSI estimator, baselines, the experiment, and figure/table output). The shared
code lives in `notebooks/_src/_header.py`; `notebooks/_src/build.py` assembles and
executes the five notebooks from the source files.

## Scripts and their mapping to the paper

| Script (`notebooks/_src/`) | Paper location | Purpose |
| --- | --- | --- |
| `_header.py` | - | Shared loaders, IGSI/sliced-Wasserstein estimators, baselines, plotting |
| `build.py` | - | Builds and executes the five notebooks |
| `nb01.py` | Experimental setup | Dataset summary and class-balance figure |
| `nb02.py` | Empirical study: predictive validity | IGSI vs test AUC correlation |
| `nb03.py` | Empirical study: imbalance robustness | Refit-inclusive std inflation |
| `nb04.py` | Empirical study: monotone invariance | Per-coordinate transform responses |
| `nb05.py` | Empirical study: overlap vs Wasserstein | Isolated comparison, five datasets |
| `nb06_revision.py` | Robustness; appendix | Inflation CIs, drift monitoring, M sensitivity |
| `nb07_rev2.py` | Applications: selectivity | Benign/malign drift vs PSI |
| `nb08_rev2b.py` | Robustness; validity; appendix | Paired test, stronger IV baseline, consistency |
| `nb09_rev3a.py` | Robustness (mechanism) | Minority-count-fixed + jackknife bias check |
| `nb09b_recheck.py` | Robustness (mechanism) | Design A vs Design B side by side |
| `nb10_rev3b.py` | Applications; appendix | Malign-type, heterogeneous-drift, bin sensitivity |
| `nb11_ir.py` | Applications: information filtering | Spam-filtering robustness and selectivity |
| `replot_sens.py` | Applications | Regenerates the selectivity/PSI figure |

## Reproduction

```bash
pip install -r requirements.txt

# Build and run the five main notebooks (writes results/):
cd notebooks/_src
python build.py

# Run an additional experiment (from notebooks/, so relative paths resolve):
cd ..
cat _src/_header.py _src/nb11_ir.py | python -   # e.g. the spam experiment
```

Results are deterministic given the fixed random seeds stated in each script.
Running times range from seconds to a few minutes per experiment.

## Data

All datasets are public benchmarks, included here for exact reproducibility.
Targets are encoded so that `y = 1` is the positive / higher-risk / relevant
class. Each dataset remains under the license of its original source; please
consult those sources for terms of use.

| file | task | source |
| --- | --- | --- |
| `credit_risk.csv` | personal-loan default | public credit-risk benchmark |
| `taiwan.parquet` | credit-card default | UCI *Default of Credit Card Clients* (Yeh & Lien, 2009) |
| `corporate_rating.csv` | corporate credit rating | public corporate-rating dataset |
| `adult.parquet` | income prediction | UCI *Adult* (Kohavi, 1996) |
| `compas.csv` | two-year recidivism | ProPublica COMPAS analysis |
| `spambase.data` | email spam filtering | UCI *Spambase* |
| `sms.tsv` | SMS spam filtering | UCI *SMS Spam Collection* |

The COMPAS data is included only to test the method across domains and carries
the well-documented fairness caveats of that dataset; no deployment use is
intended or implied.

## License

Code in this repository is released under the MIT License (see `LICENSE`). Data
files retain their original licenses as noted above.
