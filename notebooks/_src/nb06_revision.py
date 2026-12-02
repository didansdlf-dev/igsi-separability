# ---- revision experiments: inflation CI, drift monitoring, M-sensitivity ----
# Addresses reviewer concerns M2 (uncertainty of std-inflation),
# M3/M1 (an applied monitoring scenario), and M5 (sensitivity to M and cost).

import time as _time
from scipy.stats import spearmanr

# ============================================================================
# Experiment A -- bootstrap CI for the std-inflation ratio (M2)
# For each dataset we bootstrap the refit pipeline, then resample the per-ratio
# bootstrap values (double bootstrap) to obtain a 95% CI on the std-inflation
# of IGSI, KS and AUC.
# ============================================================================
N_BOOT, N_PROJ = 120, 120
CONFIG = {
    "credit_risk": dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "taiwan":      dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "corporate":   dict(rates=[0.43, 0.20, 0.10, 0.05], n_eval=1200),
    "adult":       dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "compas":      dict(rates=[0.46, 0.20, 0.10, 0.05], n_eval=3000),
}
STATS = ["IGSI-D", "KS", "AUC"]


def refit_bootstrap(name, X, y, rates, n_eval, seed=0):
    rng = np.random.default_rng(seed)
    Xg, Xb = X[y == 0], X[y == 1]
    vals = {r: {s: [] for s in STATS} for r in rates}
    for rate in rates:
        for b in range(N_BOOT):
            Xs, ys = ratio_sample(Xg, Xb, rate, n_eval, rng)
            try:
                Xtr, Xte, ytr, yte = train_test_split(
                    Xs, ys, test_size=0.4, stratify=ys,
                    random_state=int(rng.integers(1e6)))
            except ValueError:
                continue
            if ytr.sum() < 5 or yte.sum() < 5:
                continue
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(max_iter=300).fit(sc.transform(Xtr), ytr)
            sco = clf.predict_proba(sc.transform(Xte))[:, 1]
            vals[rate]["KS"].append(ks_stat(sco, yte))
            vals[rate]["AUC"].append(auc_stat(sco, yte))
            vals[rate]["IGSI-D"].append(
                igsi_d(Xte, yte, n_proj=N_PROJ, copula=True,
                       seed=int(rng.integers(1e6))))
    return {r: {s: np.array(v) for s, v in d.items()} for r, d in vals.items()}


def inflation_ci(vals, rates, n_resample=2000, seed=1):
    rng = np.random.default_rng(seed)
    lo, hi = rates[-1], rates[0]
    out = {}
    for s in STATS:
        a, b = vals[lo][s], vals[hi][s]
        ratios = np.empty(n_resample)
        for k in range(n_resample):
            ra = rng.choice(a, size=len(a), replace=True)
            rb = rng.choice(b, size=len(b), replace=True)
            ratios[k] = ra.std() / (rb.std() + 1e-12)
        out[s] = (float(np.median(ratios)),
                  float(np.percentile(ratios, 2.5)),
                  float(np.percentile(ratios, 97.5)))
    return out


ci_rows = []
for name, fn in LOADERS.items():
    X, y = fn()
    cfg = CONFIG[name]
    vals = refit_bootstrap(name, X, y, cfg["rates"], cfg["n_eval"])
    ci = inflation_ci(vals, cfg["rates"])
    row = {"dataset": name}
    for s in STATS:
        med, l, u = ci[s]
        row[s] = f"{med:.2f} [{l:.2f}, {u:.2f}]"
    ci_rows.append(row)
ci_table = pd.DataFrame(ci_rows)
ci_table.to_csv(os.path.join(TAB_DIR, "06_inflation_ci.csv"), index=False)
print("=== A: std-inflation with 95% CI ===")
print(ci_table.to_string(index=False))

# ============================================================================
# Experiment B -- applied scenario: covariate-drift monitoring (M3/M1)
# We inject progressive covariate drift (a growing mean shift on the standardized
# features of the evaluation sample) while the true class signal is unchanged,
# and track each statistic. A good monitoring signal should stay flat when the
# separable structure is intact. We report the drift-induced coefficient of
# variation of each statistic (lower = more stable monitor) under imbalance.
# ============================================================================
DRIFTS = [0.0, 0.25, 0.5, 0.75, 1.0]
drift_rows = []
drift_curor = {}
for name, fn in LOADERS.items():
    X, y = fn()
    rng = np.random.default_rng(0)
    Xg, Xb = X[y == 0], X[y == 1]
    rate = 0.05 if name in ("credit_risk", "taiwan", "adult") else 0.10
    n_eval = CONFIG[name]["n_eval"]
    # fixed logistic direction learned once on a balanced reference
    refn = min(len(Xg), len(Xb), 3000)
    ri = np.vstack([Xg[rng.choice(len(Xg), refn, replace=len(Xg) < refn)],
                    Xb[rng.choice(len(Xb), refn, replace=len(Xb) < refn)]])
    ry = np.r_[np.zeros(refn), np.ones(refn)]
    sc = StandardScaler().fit(ri)
    clf = LogisticRegression(max_iter=300).fit(sc.transform(ri), ry)
    series = {s: [] for s in ["IGSI-D", "KS", "AUC"]}
    for d in DRIFTS:
        reps = {s: [] for s in series}
        for rep in range(30):
            Xs, ys = ratio_sample(Xg, Xb, rate, n_eval, rng)
            # progressive drift: shift standardized features by d * sigma
            Xs_sc = sc.transform(Xs)
            Xs_drift = sc.inverse_transform(Xs_sc + d)
            sco = clf.predict_proba(sc.transform(Xs_drift))[:, 1]
            reps["KS"].append(ks_stat(sco, ys))
            reps["AUC"].append(auc_stat(sco, ys))
            reps["IGSI-D"].append(igsi_d(Xs_drift, ys, n_proj=100, copula=True,
                                         seed=int(rng.integers(1e6))))
        for s in series:
            series[s].append(np.mean(reps[s]))
    drift_curor[name] = {s: np.array(v) for s, v in series.items()}
    row = {"dataset": name}
    for s in series:
        arr = np.array(series[s])
        row[s + "_drift_cv"] = round(arr.std() / (abs(arr.mean()) + 1e-12), 3)
    drift_rows.append(row)
drift_table = pd.DataFrame(drift_rows)
drift_table.to_csv(os.path.join(TAB_DIR, "07_drift_monitoring.csv"), index=False)
print("\n=== B: drift-induced CV (lower = steadier monitor) ===")
print(drift_table.to_string(index=False))

# drift figure on one representative dataset (credit_risk)
rep = "credit_risk"
fig, ax = plt.subplots(figsize=(5.2, 3.4))
shades = {"IGSI-D": GREY[5], "KS": GREY[3], "AUC": GREY[1]}
mk = {"IGSI-D": "o", "KS": "s", "AUC": "^"}
for s in ["IGSI-D", "KS", "AUC"]:
    v = drift_curor[rep][s]
    v = v / v[0]  # normalize to the no-drift value for comparability
    ax.plot(DRIFTS, v, marker=mk[s], color=shades[s], label=s,
            linewidth=1.2, markeredgecolor="black", markersize=5)
ax.set_xlabel("injected covariate drift (standard deviations)")
ax.set_ylabel("statistic (normalized to no-drift)")
ax.legend(frameon=False)
save_fig(fig, "06_drift_monitoring")

# ============================================================================
# Experiment C -- sensitivity to the number of projections M (M5)
# Accuracy-time trade-off: estimation standard deviation of IGSI and wall-clock
# time as a function of M, on one dataset.
# ============================================================================
Ms = [10, 30, 60, 120, 250, 500]
Xc, yc = LOADERS["taiwan"]()
rng = np.random.default_rng(0)
idx = rng.choice(len(Xc), 6000, replace=False)
Xc, yc = Xc[idx], yc[idx]
m_rows = []
for M in Ms:
    ests = [igsi_d(Xc, yc, n_proj=M, copula=True, seed=s) for s in range(15)]
    t0 = _time.perf_counter()
    _ = igsi_d(Xc, yc, n_proj=M, copula=True, seed=0)
    dt = _time.perf_counter() - t0
    m_rows.append({"M": M, "igsi_std": round(float(np.std(ests)), 5),
                   "time_s": round(dt, 3)})
m_table = pd.DataFrame(m_rows)
m_table.to_csv(os.path.join(TAB_DIR, "08_M_sensitivity.csv"), index=False)
print("\n=== C: M sensitivity (std of estimate, time) ===")
print(m_table.to_string(index=False))

# M-sensitivity figure (std vs M, with time as annotation)
fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.plot(m_table["M"], m_table["igsi_std"], marker="o", color=GREY[5],
        markeredgecolor="black", linewidth=1.3)
ax.set_xlabel("number of projections $M$")
ax.set_ylabel("std of IGSI estimate (15 seeds)")
ax.set_xscale("log")
save_fig(fig, "07_M_sensitivity")

print("\nDONE revision experiments")
