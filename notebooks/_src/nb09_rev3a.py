# ---- round-3 ADV-5: is the imbalance robustness an artefact of n-bias? ------
# Two independent checks.
#  (1) MINORITY-COUNT-FIXED design: hold the minority-class count n1 fixed while
#      changing the positive rate (grow the majority instead). If IGSI's finite-
#      sample bias were driving the "robustness", fixing n1 should remove it.
#  (2) JACKKNIFE bias-corrected IGSI: IGSI_bc = 2*IGSI(n) - mean(IGSI(n/2)).
#      Re-measure imbalance robustness with the corrected estimator.
# If IGSI still beats KS under both, the robustness is not a bias artefact.

N_BOOT, N_PROJ = 100, 120

# fixed minority count per dataset, and the positive rates to sweep
CONFIG = {
    "credit_risk": dict(rates=[0.50, 0.20, 0.05, 0.02], n1=240),
    "taiwan":      dict(rates=[0.50, 0.20, 0.05, 0.02], n1=240),
    "corporate":   dict(rates=[0.43, 0.20, 0.10, 0.05], n1=120),
    "adult":       dict(rates=[0.50, 0.20, 0.05, 0.02], n1=240),
    "compas":      dict(rates=[0.46, 0.20, 0.10, 0.05], n1=200),
}


def sample_fixed_minority(Xg, Xb, rate, n1, rng):
    # n1 minority, n0 majority chosen so positive rate = n1/(n0+n1)
    n0 = max(int(round(n1 * (1 - rate) / rate)), n1)
    gi = rng.choice(len(Xg), n0, replace=len(Xg) < n0)
    bi = rng.choice(len(Xb), n1, replace=len(Xb) < n1)
    X = np.vstack([Xg[gi], Xb[bi]])
    y = np.r_[np.zeros(n0), np.ones(n1)]
    return X, y


def igsi_bc(X, y, n_proj, seed):
    # jackknife-style bias correction using half-samples
    full = igsi_d(X, y, n_proj=n_proj, copula=True, seed=seed)
    rng = np.random.default_rng(seed + 7)
    halves = []
    for _ in range(4):
        idx = rng.choice(len(X), len(X) // 2, replace=False)
        halves.append(igsi_d(X[idx], y[idx], n_proj=n_proj, copula=True,
                             seed=int(rng.integers(1e6))))
    return 2 * full - float(np.mean(halves))


def ks_from_logit(X, y, rng):
    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y,
                                              random_state=int(rng.integers(1e6)))
    except ValueError:
        return None
    if ytr.sum() < 5 or yte.sum() < 5:
        return None
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=300).fit(sc.transform(Xtr), ytr)
    s = clf.predict_proba(sc.transform(Xte))[:, 1]
    return ks_stat(s, yte), (Xte, yte)


rows = []
for name, fn in LOADERS.items():
    X, y = fn()
    Xg, Xb = X[y == 0], X[y == 1]
    cfg = CONFIG[name]; rates = cfg["rates"]; n1 = cfg["n1"]
    rng = np.random.default_rng(0)
    store = {r: {"IGSI": [], "IGSI_bc": [], "KS": []} for r in rates}
    for rate in rates:
        for b in range(N_BOOT):
            Xs, ys = sample_fixed_minority(Xg, Xb, rate, n1, rng)
            res = ks_from_logit(Xs, ys, rng)
            if res is None:
                continue
            ksv, (Xte, yte) = res
            store[rate]["KS"].append(ksv)
            store[rate]["IGSI"].append(
                igsi_d(Xte, yte, n_proj=N_PROJ, copula=True,
                       seed=int(rng.integers(1e6))))
            store[rate]["IGSI_bc"].append(
                igsi_bc(Xte, yte, N_PROJ, int(rng.integers(1e6))))
    lo, hi = rates[-1], rates[0]
    row = {"dataset": name}
    for s in ["IGSI", "IGSI_bc", "KS"]:
        a = np.array(store[lo][s]); b = np.array(store[hi][s])
        row[s + "_infl"] = round(a.std() / (b.std() + 1e-12), 2)
    rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(TAB_DIR, "13_bias_check.csv"), index=False)
print("=== ADV-5: std inflation with MINORITY COUNT FIXED (n1 constant) ===")
print("    (IGSI_bc = jackknife bias-corrected; lower inflation = more robust)")
print(res.to_string(index=False))
print("\nInterpretation: if IGSI and IGSI_bc inflations stay well below KS with")
print("n1 held fixed, the imbalance robustness is NOT an artefact of n-bias.")
