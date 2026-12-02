# ---- ADV-5 careful re-check --------------------------------------------------
# Run BOTH designs side by side and inspect what actually drives the result:
#   design A (original): fixed total n_eval, minority count n1 shrinks with rate
#   design B (ADV-5):    fixed minority count n1, total grows with rate
# Also report the minority count and the IGSI mean at the extreme ratios, so we
# can see whether IGSI's "robustness" in design A was really insensitivity to a
# shrinking minority sample. corporate uses a smaller n1 to avoid degeneracy.

N_BOOT, N_PROJ = 100, 120
CFG = {
    "credit_risk": dict(rates=[0.50, 0.02], n_eval=6000, n1=240),
    "taiwan":      dict(rates=[0.50, 0.02], n_eval=6000, n1=240),
    "adult":       dict(rates=[0.50, 0.02], n_eval=6000, n1=240),
    "compas":      dict(rates=[0.46, 0.05], n_eval=3000, n1=200),
}


def samp_fixed_total(Xg, Xb, rate, n, rng):
    nb = max(int(round(n * rate)), 10); ng = n - nb
    gi = rng.choice(len(Xg), ng, replace=len(Xg) < ng)
    bi = rng.choice(len(Xb), nb, replace=len(Xb) < nb)
    return np.vstack([Xg[gi], Xb[bi]]), np.r_[np.zeros(ng), np.ones(nb)], nb


def samp_fixed_minority(Xg, Xb, rate, n1, rng):
    n0 = max(int(round(n1 * (1 - rate) / rate)), n1)
    gi = rng.choice(len(Xg), n0, replace=len(Xg) < n0)
    bi = rng.choice(len(Xb), n1, replace=len(Xb) < n1)
    return np.vstack([Xg[gi], Xb[bi]]), np.r_[np.zeros(n0), np.ones(n1)], n1


def measure(Xe, ye, rng):
    try:
        Xtr, Xte, ytr, yte = train_test_split(Xe, ye, test_size=0.4, stratify=ye,
                                              random_state=int(rng.integers(1e6)))
    except ValueError:
        return None
    if ytr.sum() < 5 or yte.sum() < 5:
        return None
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=300).fit(sc.transform(Xtr), ytr)
    s = clf.predict_proba(sc.transform(Xte))[:, 1]
    return ks_stat(s, yte), igsi_d(Xte, yte, n_proj=N_PROJ, copula=True,
                                   seed=int(rng.integers(1e6)))


for name, fn in LOADERS.items():
    if name not in CFG:
        continue
    X, y = fn(); Xg, Xb = X[y == 0], X[y == 1]
    cfg = CFG[name]; hi, lo = cfg["rates"]
    for design, sampler, arg in [("A fixed-total", samp_fixed_total, cfg["n_eval"]),
                                 ("B fixed-minority", samp_fixed_minority, cfg["n1"])]:
        rng = np.random.default_rng(0)
        agg = {}
        for rate in (hi, lo):
            ks, ig, nbs = [], [], []
            for b in range(N_BOOT):
                Xe, ye, nb = sampler(Xg, Xb, rate, arg, rng)
                m = measure(Xe, ye, rng)
                if m is None:
                    continue
                ks.append(m[0]); ig.append(m[1]); nbs.append(nb)
            agg[rate] = (np.array(ks), np.array(ig), int(np.mean(nbs)))
        ks_inf = agg[lo][0].std() / (agg[hi][0].std() + 1e-12)
        ig_inf = agg[lo][1].std() / (agg[hi][1].std() + 1e-12)
        print(f"{name:<12} {design:<18} "
              f"IGSI_infl={ig_inf:5.2f}  KS_infl={ks_inf:5.2f}  "
              f"| minority n1: {agg[hi][2]}->{agg[lo][2]}  "
              f"| IGSI mean {agg[hi][1].mean():.3f}->{agg[lo][1].mean():.3f}")
    print()
