# ---- round-2 revision experiments -----------------------------------------
# R2-1 (stability vs sensitivity) + R3-1 (compare against PSI):
#   A good SEPARABILITY monitor should stay flat under benign covariate drift
#   (a shift that preserves class separability) yet respond to malign drift
#   (a shift that genuinely degrades separability). PSI measures distribution
#   movement and is expected to fire on both; this isolates IGSI's role.

import time as _time
from scipy.stats import rankdata


# ---- population stability index (PSI) on a 1D score -----------------------
def psi_score(expected, actual, bins=10):
    # quantile bins from the expected (reference) score; compare mass fractions
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    e = np.histogram(expected, qs)[0].astype(float)
    a = np.histogram(actual, qs)[0].astype(float)
    e = np.clip(e / e.sum(), 1e-6, None)
    a = np.clip(a / a.sum(), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def fit_score_direction(Xg, Xb, rng, refn=3000):
    refn = min(len(Xg), len(Xb), refn)
    ri = np.vstack([Xg[rng.choice(len(Xg), refn, replace=len(Xg) < refn)],
                    Xb[rng.choice(len(Xb), refn, replace=len(Xb) < refn)]])
    ry = np.r_[np.zeros(refn), np.ones(refn)]
    sc = StandardScaler().fit(ri)
    clf = LogisticRegression(max_iter=300).fit(sc.transform(ri), ry)
    return sc, clf


LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
STATS = ["IGSI-D", "KS", "AUC", "PSI"]


def measure(Xeval, yeval, sc, clf, ref_score):
    s = clf.predict_proba(sc.transform(Xeval))[:, 1]
    return {
        "IGSI-D": igsi_d(Xeval, yeval, n_proj=100, copula=True, seed=0),
        "KS": ks_stat(s, yeval),
        "AUC": auc_stat(s, yeval),
        "PSI": psi_score(ref_score, s),
    }


rows = []
for name, fn in LOADERS.items():
    X, y = fn()
    rng = np.random.default_rng(0)
    Xg, Xb = X[y == 0], X[y == 1]
    sc, clf = fit_score_direction(Xg, Xb, rng)
    rate = 0.1
    n_eval = 4000 if name not in ("corporate",) else 1200
    # reference (no-drift) evaluation sample and its score
    Xref, yref = ratio_sample(Xg, Xb, rate, n_eval, rng)
    ref_score = clf.predict_proba(sc.transform(Xref))[:, 1]

    def avg_measure(make_sample, L):
        acc = {k: [] for k in STATS}
        for rep in range(20):
            Xe, ye = make_sample(L)
            m = measure(Xe, ye, sc, clf, ref_score)
            for k in STATS:
                acc[k].append(m[k])
        return {k: float(np.mean(v)) for k, v in acc.items()}

    base = avg_measure(lambda L: ratio_sample(Xg, Xb, rate, n_eval, rng), 0.0)

    # benign drift: shift ALL features by L*sigma (separability preserved)
    def benign(L):
        Xe, ye = ratio_sample(Xg, Xb, rate, n_eval, rng)
        return sc.inverse_transform(sc.transform(Xe) + L), ye

    # malign drift: move minority (bad) points toward the majority mean,
    # shrinking the gap between classes (separability genuinely degraded)
    gmean = Xg.mean(0)

    def malign(L):
        Xe, ye = ratio_sample(Xg, Xb, rate, n_eval, rng)
        Xe = Xe.copy()
        mask = ye == 1
        Xe[mask] = (1 - L) * Xe[mask] + L * gmean
        return Xe, ye

    benign_hi = avg_measure(benign, 1.0)
    malign_hi = avg_measure(malign, 1.0)

    for k in STATS:
        b0 = base[k]
        db = abs(benign_hi[k] - b0) / (abs(b0) + 1e-9)   # benign response (want LOW)
        dm = abs(malign_hi[k] - b0) / (abs(b0) + 1e-9)   # malign response (want HIGH)
        selectivity = dm / (db + 1e-9)                    # want HIGH
        rows.append({"dataset": name, "statistic": k,
                     "benign_resp": round(db, 3),
                     "malign_resp": round(dm, 3),
                     "selectivity": round(selectivity, 2)})

sens = pd.DataFrame(rows)
sens.to_csv(os.path.join(TAB_DIR, "09_sensitivity_psi.csv"), index=False)
print("=== R2-1/R3-1: benign vs malign response, selectivity = malign/benign ===")
print(sens.to_string(index=False))

# summary: mean selectivity per statistic across datasets
print("\n=== mean selectivity (higher = responds to separability change, not mere shift) ===")
for k in STATS:
    sub = sens[sens["statistic"] == k]
    print(f"  {k:<8} mean benign={sub['benign_resp'].mean():.3f}  "
          f"mean malign={sub['malign_resp'].mean():.3f}  "
          f"mean selectivity={sub['selectivity'].replace([np.inf], np.nan).mean():.2f}")

# figure: benign vs malign response, averaged across datasets (greyscale)
fig, ax = plt.subplots(figsize=(5.4, 3.6))
xs = np.arange(len(STATS)); w = 0.38
bvals = [sens[sens.statistic == k]["benign_resp"].mean() for k in STATS]
mvals = [sens[sens.statistic == k]["malign_resp"].mean() for k in STATS]
ax.bar(xs - w/2, bvals, width=w, color=GREY[2], edgecolor="black",
       linewidth=0.7, label="benign drift (want low)")
ax.bar(xs + w/2, mvals, width=w, color=GREY[5], edgecolor="black",
       linewidth=0.7, label="malign drift (want high)")
ax.set_xticks(xs); ax.set_xticklabels(STATS)
ax.set_ylabel("mean relative response")
ax.legend(frameon=False)
save_fig(fig, "08_sensitivity_psi")

print("\nDONE rev2 experiment 1")
