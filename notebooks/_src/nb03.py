# ---- experiment body: imbalance robustness (refit-inclusive) ---------------
# At each target positive rate we RE-TRAIN a logistic model on that ratio's
# data and measure KS / AUC on its test scores and IGSI-D on the test features.
# Bootstrap std-inflation (std at the lowest rate / std at the highest rate)
# measures how much each statistic destabilizes under growing imbalance.

N_BOOT, N_PROJ = 100, 120
CONFIG = {
    "credit_risk": dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "taiwan":      dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "corporate":   dict(rates=[0.43, 0.20, 0.10, 0.05], n_eval=1200),
    "adult":       dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "compas":      dict(rates=[0.46, 0.20, 0.10, 0.05], n_eval=3000),
}

summary_rows = []
for name, fn in LOADERS.items():
    X, y = fn()
    Xg, Xb = X[y == 0], X[y == 1]
    rates = CONFIG[name]["rates"]; n_eval = CONFIG[name]["n_eval"]
    rng = np.random.default_rng(0)
    std_by_rate = {r: {"IGSI-D": [], "KS": [], "AUC": []} for r in rates}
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
            std_by_rate[rate]["KS"].append(ks_stat(sco, yte))
            std_by_rate[rate]["AUC"].append(auc_stat(sco, yte))
            std_by_rate[rate]["IGSI-D"].append(
                igsi_d(Xte, yte, n_proj=N_PROJ, copula=True,
                       seed=int(rng.integers(1e6))))
    lo, hi = rates[-1], rates[0]
    row = {"dataset": name}
    for stat in ["IGSI-D", "KS", "AUC"]:
        a = np.array(std_by_rate[lo][stat]); b = np.array(std_by_rate[hi][stat])
        row[stat + "_std_inflation"] = round(a.std() / (b.std() + 1e-12), 2)
    summary_rows.append(row)

robust = pd.DataFrame(summary_rows)
robust.to_csv(os.path.join(TAB_DIR, "03_imbalance_robustness.csv"), index=False)

# grouped greyscale bar chart of std-inflation per dataset
fig, ax = plt.subplots(figsize=(7, 3.6))
stats = ["IGSI-D", "KS", "AUC"]
shades = [GREY[5], GREY[3], GREY[1]]
xpos = np.arange(len(robust)); w = 0.26
for i, (stat, sh) in enumerate(zip(stats, shades)):
    ax.bar(xpos + (i - 1) * w, robust[stat + "_std_inflation"], width=w,
           color=sh, edgecolor="black", linewidth=0.7, label=stat)
ax.set_xticks(xpos); ax.set_xticklabels(robust["dataset"], rotation=20)
ax.set_ylabel("std inflation (lower = more robust)")
ax.legend(frameon=False)
save_fig(fig, "03_imbalance_robustness")

robust
