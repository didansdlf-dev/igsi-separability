# ---- experiment body: overlap vs Wasserstein (isolated comparison) ---------
# Give both statistics the SAME copula (rank) projection pipeline and change
# only the 1D measure: overlap (1 - total variation) vs Wasserstein distance.
# Compare their bootstrap std-inflation under growing imbalance across all five
# datasets. This isolates the overlap-vs-distance choice from the copula
# preprocessing (which alone gives monotone invariance).

N_BOOT, N_PROJ = 100, 120
CONFIG = {
    "credit_risk": dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "taiwan":      dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "corporate":   dict(rates=[0.43, 0.20, 0.10, 0.05], n_eval=1200),
    "adult":       dict(rates=[0.50, 0.20, 0.05, 0.02], n_eval=6000),
    "compas":      dict(rates=[0.46, 0.20, 0.10, 0.05], n_eval=3000),
}


def both_stats(X, y, n_proj, rng):
    # overlap and Wasserstein on identical random rank-projections
    Z = rank_cols(X)
    d = Z.shape[1]
    edges = np.linspace(0, 1, 129)
    ov = np.empty(n_proj); wa = np.empty(n_proj)
    for m in range(n_proj):
        th = rng.standard_normal(d); th /= np.linalg.norm(th)
        s = Z @ th
        r = rankdata(s) / len(s)
        s0, s1 = r[y == 0], r[y == 1]
        h0, _ = np.histogram(s0, edges); h1, _ = np.histogram(s1, edges)
        p0, p1 = h0 / h0.sum(), h1 / h1.sum()
        ov[m] = 1 - 0.5 * np.abs(p0 - p1).sum()
        wa[m] = wasserstein_distance(s[y == 0], s[y == 1])
    return 1 - ov.mean(), wa.mean()


rows = []
for name, fn in LOADERS.items():
    X, y = fn()
    Xg, Xb = X[y == 0], X[y == 1]
    rates = CONFIG[name]["rates"]; n_eval = CONFIG[name]["n_eval"]
    rng = np.random.default_rng(0)
    store = {r: {"overlap": [], "wass": []} for r in rates}
    for rate in rates:
        for b in range(N_BOOT):
            Xs, ys = ratio_sample(Xg, Xb, rate, n_eval, rng)
            ov, wa = both_stats(Xs, ys, N_PROJ, rng)
            store[rate]["overlap"].append(ov)
            store[rate]["wass"].append(wa)
    lo, hi = rates[-1], rates[0]
    ov_lo, ov_hi = np.array(store[lo]["overlap"]), np.array(store[hi]["overlap"])
    wa_lo, wa_hi = np.array(store[lo]["wass"]), np.array(store[hi]["wass"])
    rows.append({
        "dataset": name,
        "overlap_std_inflation": round(ov_lo.std() / (ov_hi.std() + 1e-12), 2),
        "wasserstein_std_inflation": round(wa_lo.std() / (wa_hi.std() + 1e-12), 2),
    })

ovw = pd.DataFrame(rows)
ovw.to_csv(os.path.join(TAB_DIR, "05_overlap_vs_wasserstein.csv"), index=False)

# greyscale grouped bar chart
fig, ax = plt.subplots(figsize=(7, 3.6))
xpos = np.arange(len(ovw)); w = 0.36
ax.bar(xpos - w / 2, ovw["overlap_std_inflation"], width=w, color=GREY[5],
       edgecolor="black", linewidth=0.7, label="overlap (IGSI)")
ax.bar(xpos + w / 2, ovw["wasserstein_std_inflation"], width=w, color=GREY[2],
       edgecolor="black", linewidth=0.7, label="Wasserstein")
ax.axhline(1.0, color="black", linewidth=0.7, linestyle="--")
ax.set_xticks(xpos); ax.set_xticklabels(ovw["dataset"], rotation=20)
ax.set_ylabel("std inflation (lower = more robust)")
ax.legend(frameon=False)
save_fig(fig, "05_overlap_vs_wasserstein")

ovw
