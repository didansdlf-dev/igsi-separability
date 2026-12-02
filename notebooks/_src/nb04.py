# ---- experiment body: monotone invariance ----------------------------------
# Apply per-coordinate monotone transforms (each feature gets its own
# log / square / mixed map) and measure how much each multivariate separability
# statistic changes. A rank-based (copula) pipeline should be invariant.

def per_coord_transform(X, kind, rng):
    Xn = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-12)
    out = np.empty_like(Xn)
    for j in range(Xn.shape[1]):
        c = Xn[:, j]
        if kind == "identity":
            out[:, j] = c
        elif kind == "log":
            out[:, j] = np.log1p(c)
        elif kind == "square":
            out[:, j] = c ** 2
        elif kind == "mixed":
            f = rng.integers(0, 4)
            if f == 0:   out[:, j] = np.log1p(c)
            elif f == 1: out[:, j] = c ** 2
            elif f == 2: out[:, j] = np.sqrt(c)
            else:        out[:, j] = 1 / (1 + np.exp(-6 * (c - 0.5)))
    return out


def logistic_ks_auc(X, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y,
                                          random_state=seed)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=400).fit(sc.transform(Xtr), ytr)
    s = clf.predict_proba(sc.transform(Xte))[:, 1]
    return ks_stat(s, yte), auc_stat(s, yte)


def measure_all(X, y, seed=0):
    ks, auc = logistic_ks_auc(X, y, seed=seed)
    return {
        "IGSI-raw": igsi_d(X, y, copula=False, seed=seed),
        "IGSI-copula": igsi_d(X, y, copula=True, seed=seed),
        "slicedW-raw": sliced_wass(X, y, copula=False, seed=seed),
        "slicedW-copula": sliced_wass(X, y, copula=True, seed=seed),
        "KS-logit": ks,
        "AUC-logit": auc,
    }


measures = ["IGSI-raw", "IGSI-copula", "slicedW-raw", "slicedW-copula",
            "KS-logit", "AUC-logit"]
transforms = ["identity", "log", "square", "mixed"]

rows = []
max_change = {m: [] for m in measures}
for name in ["credit_risk", "taiwan"]:
    X, y = LOADERS[name]()
    base = measure_all(X, y, seed=0)
    rng = np.random.default_rng(1)
    changes = {m: [] for m in measures}
    for t in transforms:
        if t == "identity":
            continue
        Xt = per_coord_transform(X, t, rng)
        cur = measure_all(Xt, y, seed=0)
        for m in measures:
            changes[m].append(abs(cur[m] - base[m]) / (abs(base[m]) + 1e-12))
    for m in measures:
        mx = max(changes[m])
        max_change[m].append(mx)
        rows.append({"dataset": name, "statistic": m,
                     "max_rel_change": round(mx, 4)})

invar = pd.DataFrame(rows)
invar.to_csv(os.path.join(TAB_DIR, "04_monotone_invariance.csv"), index=False)

# greyscale bar chart: mean max relative change per statistic
fig, ax = plt.subplots(figsize=(7, 3.4))
means = [np.mean(max_change[m]) for m in measures]
bars = ax.bar(measures, means, color=GREY[3], edgecolor="black", linewidth=0.7)
ax.set_ylabel("max relative change (0 = invariant)")
plt.xticks(rotation=25, ha="right")
save_fig(fig, "04_monotone_invariance")

invar
