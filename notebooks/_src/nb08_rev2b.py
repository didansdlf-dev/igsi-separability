# ---- round-2 revision experiments (part 2) ---------------------------------
# R2-3 paired test: is KS's std-inflation significantly larger than IGSI's?
# R3-2 stronger IV baseline: use the IV of the multivariate logistic score.
# R2-2 empirical consistency: IGSI converges as n, M, B grow.

from scipy.stats import rankdata

N_BOOT, N_PROJ = 120, 120
CONFIG = {
    "credit_risk": dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "taiwan":      dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "corporate":   dict(rates=[0.43, 0.20, 0.10, 0.05], n_eval=1200),
    "adult":       dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "compas":      dict(rates=[0.46, 0.20, 0.10, 0.05], n_eval=3000),
}


# ====================================================================
# R2-3: paired bootstrap test on the inflation DIFFERENCE (KS - IGSI)
# We collect, per ratio, the bootstrap arrays for IGSI and KS, then resample
# a COMMON set of bootstrap indices (pairing the two statistics), recompute
# each inflation, and form the difference. A CI on the difference that lies
# entirely above zero is evidence that KS inflates more than IGSI.
# ====================================================================
def refit_arrays(name, X, y, rates, n_eval, seed=0):
    rng = np.random.default_rng(seed)
    Xg, Xb = X[y == 0], X[y == 1]
    out = {r: {"IGSI-D": [], "KS": []} for r in rates}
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
            out[rate]["KS"].append(ks_stat(sco, yte))
            out[rate]["IGSI-D"].append(
                igsi_d(Xte, yte, n_proj=N_PROJ, copula=True,
                       seed=int(rng.integers(1e6))))
    return {r: {k: np.array(v) for k, v in d.items()} for r, d in out.items()}


def paired_diff_ci(arrs, rates, n_res=3000, seed=1):
    rng = np.random.default_rng(seed)
    lo, hi = rates[-1], rates[0]
    n_lo = min(len(arrs[lo]["IGSI-D"]), len(arrs[lo]["KS"]))
    n_hi = min(len(arrs[hi]["IGSI-D"]), len(arrs[hi]["KS"]))
    diffs = np.empty(n_res)
    for k in range(n_res):
        ilo = rng.integers(0, n_lo, n_lo)
        ihi = rng.integers(0, n_hi, n_hi)
        inf_ig = arrs[lo]["IGSI-D"][ilo].std() / (arrs[hi]["IGSI-D"][ihi].std() + 1e-12)
        inf_ks = arrs[lo]["KS"][ilo].std() / (arrs[hi]["KS"][ihi].std() + 1e-12)
        diffs[k] = inf_ks - inf_ig
    return (float(np.median(diffs)),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


rows = []
for name, fn in LOADERS.items():
    X, y = fn()
    cfg = CONFIG[name]
    arrs = refit_arrays(name, X, y, cfg["rates"], cfg["n_eval"])
    med, l, u = paired_diff_ci(arrs, cfg["rates"])
    rows.append({"dataset": name,
                 "KS_minus_IGSI_inflation": f"{med:.2f} [{l:.2f}, {u:.2f}]",
                 "CI_above_zero": "yes" if l > 0 else "no"})
paired = pd.DataFrame(rows)
paired.to_csv(os.path.join(TAB_DIR, "10_paired_test.csv"), index=False)
print("=== R2-3: paired inflation difference (KS - IGSI), 95% CI ===")
print(paired.to_string(index=False))


# ====================================================================
# R3-2: stronger IV baseline -- IV of the multivariate logistic score.
# Re-run predictive validity with IGSI, univariate max-IV, AND logit-score IV.
# ====================================================================
def iv_binned(score, y, bins=10):
    try:
        qs = np.unique(np.quantile(score, np.linspace(0, 1, bins + 1)))
        if len(qs) < 3:
            return 0.0
        idx = np.digitize(score, qs[1:-1])
    except Exception:
        return 0.0
    t1 = max(int(y.sum()), 1); t0 = max(int((1 - y).sum()), 1)
    iv = 0.0
    for b in np.unique(idx):
        m = idx == b
        d1 = max(int(y[m].sum()), 0) / t1
        d0 = max(int((1 - y[m]).sum()), 0) / t0
        if d1 > 0 and d0 > 0:
            iv += (d1 - d0) * np.log(d1 / d0)
    return iv


from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

Xall, yall = LOADERS["credit_risk"]()
d = Xall.shape[1]
rng = np.random.default_rng(0)
rec = []
for s in range(60):
    k = int(rng.integers(1, d + 1))
    feats = rng.choice(d, size=k, replace=False)
    idx = rng.choice(len(Xall), size=6000, replace=False)
    Xx = Xall[np.ix_(idx, feats)]; yy = yall[idx]
    if yy.sum() < 30 or (1 - yy).sum() < 30:
        continue
    Xtr, Xte, ytr, yte = train_test_split(Xx, yy, test_size=0.4, stratify=yy,
                                          random_state=int(rng.integers(1e6)))
    igd = igsi_d(Xtr, ytr, n_proj=150, copula=True, seed=1)
    maxiv = max(iv_binned(Xtr[:, j], ytr) for j in range(Xtr.shape[1]))
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=300).fit(sc.transform(Xtr), ytr)
    logit_iv = iv_binned(clf.predict_proba(sc.transform(Xtr))[:, 1], ytr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    aucs = []
    m = LogisticRegression(max_iter=200).fit(Xtr_s, ytr); aucs.append(roc_auc_score(yte, m.predict_proba(Xte_s)[:, 1]))
    m = HistGradientBoostingClassifier(max_iter=120, random_state=0).fit(Xtr, ytr); aucs.append(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
    m = MLPClassifier(hidden_layer_sizes=(32,), max_iter=120, random_state=0).fit(Xtr_s, ytr); aucs.append(roc_auc_score(yte, m.predict_proba(Xte_s)[:, 1]))
    rec.append((igd, maxiv, logit_iv, float(np.mean(aucs))))
arr = np.array(rec)
res = []
for i, nm in enumerate(["IGSI-D", "max-IV (univariate)", "IV (logit score)"]):
    rho, p = spearmanr(arr[:, i], arr[:, 3])
    res.append({"statistic": nm, "spearman_rho": round(float(rho), 3), "p": float(p)})
ivres = pd.DataFrame(res)
ivres.to_csv(os.path.join(TAB_DIR, "11_iv_baseline.csv"), index=False)
print("\n=== R3-2: predictive validity with stronger IV baselines ===")
print(ivres.to_string(index=False))


# ====================================================================
# R2-2: empirical consistency -- IGSI vs sample size n (value + spread)
# ====================================================================
Xc, yc = LOADERS["taiwan"]()
ns = [500, 1000, 2000, 5000, 10000, 20000]
crow = []
for nn in ns:
    vals = []
    for seed in range(12):
        rr = np.random.default_rng(seed)
        idx = rr.choice(len(Xc), min(nn, len(Xc)), replace=False)
        vals.append(igsi_d(Xc[idx], yc[idx], n_proj=200, copula=True, seed=seed))
    crow.append({"n": nn, "igsi_mean": round(float(np.mean(vals)), 4),
                 "igsi_std": round(float(np.std(vals)), 4)})
conv = pd.DataFrame(crow)
conv.to_csv(os.path.join(TAB_DIR, "12_consistency_n.csv"), index=False)
print("\n=== R2-2: empirical consistency vs sample size n ===")
print(conv.to_string(index=False))

# consistency figure
fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.errorbar(conv["n"], conv["igsi_mean"], yerr=conv["igsi_std"], marker="o",
            color=GREY[5], ecolor=GREY[3], markeredgecolor="black",
            capsize=3, linewidth=1.2)
ax.set_xscale("log"); ax.set_xlabel("sample size $n$")
ax.set_ylabel("IGSI estimate (mean $\\pm$ s.d., 12 seeds)")
save_fig(fig, "09_consistency_n")

print("\nDONE rev2 experiment 2")
