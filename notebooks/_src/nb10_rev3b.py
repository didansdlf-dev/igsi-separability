# ---- round-3 ADV-1/2/3: is the selectivity result robust to design choices? --
# ADV-1: try THREE malign-drift types, including one overlap should handle poorly
#        (a) body shift  (b) tail spread (minority variance up, body fixed)
#        (c) correlation/rotation of minority cloud
# ADV-2: a realistic HETEROGENEOUS benign drift (per-feature shifts + mild
#        random linear mixing), not a uniform translation.
# ADV-3: recompute benign/malign responses across bins and M to check the
#        conclusion is not an artefact of those knobs.
# We report IGSI and KS responses; if IGSI loses on the tail-spread malign, we
# report it honestly.

rng_master = np.random.default_rng(0)
DATASETS = ["credit_risk", "taiwan"]


def eval_sample(Xg, Xb, rate, n, rng):
    nb = max(int(round(n * rate)), 10); ng = n - nb
    gi = rng.choice(len(Xg), ng, replace=len(Xg) < ng)
    bi = rng.choice(len(Xb), nb, replace=len(Xb) < nb)
    return np.vstack([Xg[gi], Xb[bi]]), np.r_[np.zeros(ng), np.ones(nb)]


def igsi_ks(X, y, sc, clf, bins, M, rng):
    s = clf.predict_proba(sc.transform(X))[:, 1]
    ig = igsi_d(X, y, n_proj=M, bins=bins, copula=True, seed=int(rng.integers(1e6)))
    return ig, ks_stat(s, y)


# malign drift variants ------------------------------------------------------
def malign_body(X, y, L, gmean, rng):
    X = X.copy(); m = y == 1
    X[m] = (1 - L) * X[m] + L * gmean
    return X

def malign_tail(X, y, L, gmean, rng):
    # inflate minority variance around its own mean (heavier tails, body fixed)
    X = X.copy(); m = y == 1
    mu = X[m].mean(0)
    X[m] = mu + (1 + 2 * L) * (X[m] - mu)
    return X

def malign_rot(X, y, L, gmean, rng):
    # mix minority features by a random near-identity linear map
    X = X.copy(); m = y == 1
    d = X.shape[1]
    A = np.eye(d) + L * rng.standard_normal((d, d)) / np.sqrt(d)
    mu = X[m].mean(0)
    X[m] = mu + (X[m] - mu) @ A.T
    return X

def benign_hetero(X, y, L, rng):
    # per-feature shift of random sign/size + mild random linear mixing
    d = X.shape[1]
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    shift = L * rng.uniform(-1, 1, d)
    A = np.eye(d) + 0.3 * L * rng.standard_normal((d, d)) / np.sqrt(d)
    Z2 = (Z + shift) @ A.T
    return sc.inverse_transform(Z2)


def response(stat_fn, base_val, drift_fn):
    v = drift_fn()
    return abs(v - base_val) / (abs(base_val) + 1e-9)


print("=== ADV-1/2/3: responses under design variations (credit_risk, taiwan) ===")
print("malign types: body / tail / rotation ; benign: heterogeneous")
print(f"{'data':<12}{'bins':>5}{'M':>5} | "
      f"{'IG_benign':>10}{'KS_benign':>10} | "
      f"{'IG_body':>8}{'KS_body':>8}{'IG_tail':>8}{'KS_tail':>8}{'IG_rot':>8}{'KS_rot':>8}")

rows = []
for name in DATASETS:
    X, y = LOADERS[name]()
    Xg, Xb = X[y == 0], X[y == 1]
    gmean = Xg.mean(0)
    rate, n = 0.1, 4000
    for bins, M in [(128, 120), (32, 120), (512, 120), (128, 60), (128, 250)]:
        rng = np.random.default_rng(1)
        sc, clf = None, None
        # fixed score direction on balanced reference
        refn = min(len(Xg), len(Xb), 3000)
        ri = np.vstack([Xg[rng.choice(len(Xg), refn, replace=False)],
                        Xb[rng.choice(len(Xb), refn, replace=len(Xb) < refn)]])
        ry = np.r_[np.zeros(refn), np.ones(refn)]
        sc = StandardScaler().fit(ri)
        clf = LogisticRegression(max_iter=300).fit(sc.transform(ri), ry)

        def avg(drift_build):
            igs, kss = [], []
            for _ in range(15):
                Xe, ye = eval_sample(Xg, Xb, rate, n, rng)
                Xd = drift_build(Xe, ye)
                ig, ks = igsi_ks(Xd, ye, sc, clf, bins, M, rng)
                igs.append(ig); kss.append(ks)
            return np.mean(igs), np.mean(kss)

        ig0, ks0 = avg(lambda Xe, ye: Xe)
        igb, ksb = avg(lambda Xe, ye: benign_hetero(Xe, ye, 1.0, rng))
        igbody, ksbody = avg(lambda Xe, ye: malign_body(Xe, ye, 1.0, gmean, rng))
        igtail, kstail = avg(lambda Xe, ye: malign_tail(Xe, ye, 1.0, gmean, rng))
        igrot, ksrot = avg(lambda Xe, ye: malign_rot(Xe, ye, 1.0, gmean, rng))

        def rel(a, b): return abs(a - b) / (abs(b) + 1e-9)
        r = dict(data=name, bins=bins, M=M,
                 IG_benign=rel(igb, ig0), KS_benign=rel(ksb, ks0),
                 IG_body=rel(igbody, ig0), KS_body=rel(ksbody, ks0),
                 IG_tail=rel(igtail, ig0), KS_tail=rel(kstail, ks0),
                 IG_rot=rel(igrot, ig0), KS_rot=rel(ksrot, ks0))
        rows.append(r)
        print(f"{name:<12}{bins:>5}{M:>5} | "
              f"{r['IG_benign']:>10.3f}{r['KS_benign']:>10.3f} | "
              f"{r['IG_body']:>8.2f}{r['KS_body']:>8.2f}"
              f"{r['IG_tail']:>8.2f}{r['KS_tail']:>8.2f}"
              f"{r['IG_rot']:>8.2f}{r['KS_rot']:>8.2f}")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(TAB_DIR, "14_selectivity_robustness.csv"), index=False)
print("\nHonest read: compare IG vs KS on each malign type. Tail-spread is the")
print("adversarial case for overlap; report whatever it shows.")
