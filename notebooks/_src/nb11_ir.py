# ---- information-filtering experiment: spam detection (for IP&M) ------------
# Demonstrate IGSI on two canonical information-filtering tasks where the
# "positive" (relevant/unwanted) class is rare, mirroring the rare-relevant
# regime common in information retrieval. We reproduce the two headline
# behaviours on these tasks: minority-scarcity robustness and selectivity.

from sklearn.feature_extraction.text import TfidfVectorizer

DATA = os.path.join("..", "data")


def load_spambase():
    # 57 numeric features (word/char frequencies), last column is the label
    df = pd.read_csv(os.path.join(DATA, "spambase.data"), header=None)
    y = df.iloc[:, -1].astype(int).values          # 1 = spam
    X = df.iloc[:, :-1].astype(float).values
    return X, y


def load_sms():
    # label \t text ; vectorize to TF-IDF features
    rows = []
    with open(os.path.join(DATA, "sms.tsv"), encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                rows.append(parts)
    lab = np.array([1 if r[0].strip() == "spam" else 0 for r in rows])
    txt = [r[1] for r in rows]
    vec = TfidfVectorizer(max_features=200, stop_words="english", min_df=3)
    X = vec.fit_transform(txt).toarray()
    return X, lab


IR = {"spambase": load_spambase, "sms_spam": load_sms}

for name, fn in IR.items():
    X, y = fn()
    print(f"{name}: X={X.shape}, spam rate={y.mean()*100:.1f}%")

# ---------- (A) minority-scarcity robustness (realistic design) -------------
N_BOOT, N_PROJ = 100, 120
# positive rates to sweep down to the rare-relevant regime; sms is already rare
RCFG = {
    "spambase": dict(rates=[0.39, 0.20, 0.05, 0.02], n_eval=3000),
    "sms_spam": dict(rates=[0.13, 0.08, 0.04, 0.02], n_eval=4000),
}

rob_rows = []
for name, fn in IR.items():
    X, y = fn()
    Xg, Xb = X[y == 0], X[y == 1]
    rates = RCFG[name]["rates"]; n_eval = RCFG[name]["n_eval"]
    rng = np.random.default_rng(0)
    store = {r: {"IGSI": [], "KS": [], "AUC": []} for r in rates}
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
            s = clf.predict_proba(sc.transform(Xte))[:, 1]
            store[rate]["KS"].append(ks_stat(s, yte))
            store[rate]["AUC"].append(auc_stat(s, yte))
            store[rate]["IGSI"].append(
                igsi_d(Xte, yte, n_proj=N_PROJ, copula=True,
                       seed=int(rng.integers(1e6))))
    lo, hi = rates[-1], rates[0]
    row = {"dataset": name}
    for s in ["IGSI", "KS", "AUC"]:
        a = np.array(store[lo][s]); b = np.array(store[hi][s])
        row[s + "_infl"] = round(a.std() / (b.std() + 1e-12), 2)
    rob_rows.append(row)

robir = pd.DataFrame(rob_rows)
robir.to_csv(os.path.join(TAB_DIR, "15_ir_robustness.csv"), index=False)
print("\n=== (A) IR minority-scarcity robustness: std inflation (lower=robust) ===")
print(robir.to_string(index=False))

# ---------- (B) selectivity on the IR tasks ---------------------------------
def fit_dir(Xg, Xb, rng, refn=2000):
    refn = min(len(Xg), len(Xb), refn)
    ri = np.vstack([Xg[rng.choice(len(Xg), refn, replace=len(Xg) < refn)],
                    Xb[rng.choice(len(Xb), refn, replace=len(Xb) < refn)]])
    ry = np.r_[np.zeros(refn), np.ones(refn)]
    sc = StandardScaler().fit(ri)
    clf = LogisticRegression(max_iter=300).fit(sc.transform(ri), ry)
    return sc, clf

sel_rows = []
for name, fn in IR.items():
    X, y = fn()
    Xg, Xb = X[y == 0], X[y == 1]
    gmean = Xg.mean(0)
    rng = np.random.default_rng(0)
    sc, clf = fit_dir(Xg, Xb, rng)
    rate, n_eval = 0.05, 3000

    def avg(build):
        acc = {"IGSI": [], "KS": [], "AUC": []}
        for _ in range(20):
            Xe, ye = ratio_sample(Xg, Xb, rate, n_eval, rng)
            Xd = build(Xe, ye)
            s = clf.predict_proba(sc.transform(Xd))[:, 1]
            acc["KS"].append(ks_stat(s, ye)); acc["AUC"].append(auc_stat(s, ye))
            acc["IGSI"].append(igsi_d(Xd, ye, n_proj=100, copula=True,
                                      seed=int(rng.integers(1e6))))
        return {k: np.mean(v) for k, v in acc.items()}

    base = avg(lambda Xe, ye: Xe)
    benign = avg(lambda Xe, ye: sc.inverse_transform(sc.transform(Xe) + 1.0))
    def mal(Xe, ye):
        Xe = Xe.copy(); m = ye == 1; Xe[m] = 0.0 * Xe[m] + 1.0 * gmean; return Xe
    malign = avg(mal)
    for s in ["IGSI", "KS", "AUC"]:
        db = abs(benign[s] - base[s]) / (abs(base[s]) + 1e-9)
        dm = abs(malign[s] - base[s]) / (abs(base[s]) + 1e-9)
        sel_rows.append({"dataset": name, "statistic": s,
                         "benign_resp": round(db, 3), "malign_resp": round(dm, 3)})

selir = pd.DataFrame(sel_rows)
selir.to_csv(os.path.join(TAB_DIR, "16_ir_selectivity.csv"), index=False)
print("\n=== (B) IR selectivity: benign (want low) vs malign (want high) ===")
print(selir.to_string(index=False))

# figure: IR robustness (greyscale)
fig, ax = plt.subplots(figsize=(5.4, 3.4))
stats = ["IGSI", "KS", "AUC"]; shades = [GREY[5], GREY[3], GREY[1]]
xpos = np.arange(len(robir)); w = 0.26
for i, (st, sh) in enumerate(zip(stats, shades)):
    ax.bar(xpos + (i - 1) * w, robir[st + "_infl"], width=w, color=sh,
           edgecolor="black", linewidth=0.7, label=st)
ax.set_xticks(xpos); ax.set_xticklabels(["Spambase (email)", "SMS Spam"])
ax.set_ylabel("std inflation (lower = more robust)")
ax.legend(frameon=False)
save_fig(fig, "10_ir_robustness")

print("\nDONE IR experiment")
