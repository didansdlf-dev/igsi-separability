# ---- experiment body: predictive validity ----------------------------------
# Across many random feature-subset / subsample scenarios, correlate each
# model-free separability statistic (computed on train features) with the
# downstream test AUC (mean of LogReg, GBM, MLP). Rank correlation (Spearman)
# reports how well each statistic predicts achievable performance.

def univariate_ks_mean(X, y):
    return float(np.mean([ks_stat(X[:, j], y) for j in range(X.shape[1])]))


def iv_stat(x, y, bins=10):
    x = np.asarray(x, float); y = np.asarray(y).astype(int)
    try:
        qs = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if len(qs) < 3:
            return 0.0
        idx = np.digitize(x, qs[1:-1])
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


def max_iv(X, y):
    return max(iv_stat(X[:, j], y) for j in range(X.shape[1]))


BASE = "credit_risk"
Xall, yall = LOADERS[BASE]()
d = Xall.shape[1]
rng = np.random.default_rng(0)
N_SCEN, SUB_N = 60, 6000

rec = []
for s in range(N_SCEN):
    k = int(rng.integers(1, d + 1))
    feats = rng.choice(d, size=k, replace=False)
    idx = rng.choice(len(Xall), size=SUB_N, replace=False)
    X = Xall[np.ix_(idx, feats)]; y = yall[idx]
    if y.sum() < 30 or (1 - y).sum() < 30:
        continue
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y,
                                          random_state=int(rng.integers(1e6)))
    igd = igsi_d(Xtr, ytr, n_proj=150, copula=True, seed=1)
    ksm = univariate_ks_mean(Xtr, ytr)
    ivm = max_iv(Xtr, ytr)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    aucs = []
    m = LogisticRegression(max_iter=200).fit(Xtr_s, ytr)
    aucs.append(roc_auc_score(yte, m.predict_proba(Xte_s)[:, 1]))
    m = HistGradientBoostingClassifier(max_iter=120, random_state=0).fit(Xtr, ytr)
    aucs.append(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
    m = MLPClassifier(hidden_layer_sizes=(32,), max_iter=120, random_state=0).fit(Xtr_s, ytr)
    aucs.append(roc_auc_score(yte, m.predict_proba(Xte_s)[:, 1]))
    rec.append((igd, ksm, ivm, float(np.mean(aucs))))

arr = np.array(rec)
cols = ["IGSI-D", "univariate-KS", "max-IV"]
res = []
for i, c in enumerate(cols):
    rho, p = spearmanr(arr[:, i], arr[:, 3])
    res.append({"statistic": c, "spearman_rho": round(float(rho), 3),
                "p_value": float(p)})
validity = pd.DataFrame(res)
validity.to_csv(os.path.join(TAB_DIR, "02_predictive_validity.csv"), index=False)

# scatter: IGSI-D vs test AUC (greyscale)
fig, ax = plt.subplots(figsize=(4.2, 4.0))
ax.scatter(arr[:, 0], arr[:, 3], s=28, color=GREY[4], edgecolor="black",
           linewidth=0.6, alpha=0.85)
ax.set_xlabel("IGSI-D (train feature space)")
ax.set_ylabel("test AUC (mean of 3 classifiers)")
save_fig(fig, "02_igsi_vs_test_auc")

validity
