# ---- imports and global configuration --------------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

# ---- greyscale, publication-quality plotting style -------------------------
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "font.family": "serif",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "image.cmap": "Greys",
})
GREY = sns.color_palette("Greys", n_colors=6)

DATA_DIR = os.path.join("..", "data")
FIG_DIR = os.path.join("..", "results", "figures")
TAB_DIR = os.path.join("..", "results", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)


def save_fig(fig, name):
    # Save a figure as PNG and PDF at 600 dpi; no title/caption, no path output.
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, name + "." + ext),
                    dpi=600, bbox_inches="tight")
    plt.close(fig)


# ---- categorical handling + one-hot ----------------------------------------
def is_cat(s):
    return not pd.api.types.is_numeric_dtype(s)


def onehot(df):
    cat = [c for c in df.columns if is_cat(df[c])]
    num = [c for c in df.columns if c not in cat]
    Xnum = df[num].apply(pd.to_numeric, errors="coerce")
    if cat:
        Xcat = pd.get_dummies(df[cat].astype(str), drop_first=True).astype(float)
        X = pd.concat([Xnum, Xcat], axis=1)
    else:
        X = Xnum
    med = X.median(numeric_only=True)
    return X.fillna(med).fillna(0.0)


# ---- dataset loaders (y = 1 is the positive / high-risk class) --------------
def load_credit_risk():
    df = pd.read_csv(os.path.join(DATA_DIR, "credit_risk.csv"))
    y = df["loan_status"].astype(int).values
    X = onehot(df.drop(columns=["loan_status"]))
    return X.values.astype(float), y


def load_taiwan():
    df = pd.read_parquet(os.path.join(DATA_DIR, "taiwan.parquet"))
    y = df["DEFAULT"].astype(int).values
    drop = [c for c in ["DEFAULT", "AGE_YEARS", "SEX_STD", "VIP"] if c in df.columns]
    return df.drop(columns=drop).values.astype(float), y


def load_corporate():
    df = pd.read_csv(os.path.join(DATA_DIR, "corporate_rating.csv"))
    inv = {"AAA", "AA", "A", "BBB"}
    y = (~df["Rating"].isin(inv)).astype(int).values
    drop = [c for c in ["Rating", "Name", "Symbol", "Rating Agency Name",
                        "Rating_Agency_Name", "Date"] if c in df.columns]
    X = onehot(df.drop(columns=drop))
    return X.values.astype(float), y


def load_adult():
    df = pd.read_parquet(os.path.join(DATA_DIR, "adult.parquet"))
    y = df["HIGH_INCOME"].astype(int).values
    drop = [c for c in ["HIGH_INCOME", "income", "AGE_YEARS", "SEX_STD",
                        "EDU_STD", "VIP", "fnlwgt"] if c in df.columns]
    X = onehot(df.drop(columns=drop))
    return X.values.astype(float), y


def load_compas():
    df = pd.read_csv(os.path.join(DATA_DIR, "compas.csv"))
    m = ((df["days_b_screening_arrest"] <= 30)
         & (df["days_b_screening_arrest"] >= -30)
         & (df["is_recid"] != -1)
         & (df["c_charge_degree"] != "O")
         & (df["score_text"] != "N/A"))
    df = df[m].copy()
    y = df["two_year_recid"].astype(int).values
    feats = ["age", "priors_count", "juv_fel_count", "juv_misd_count",
             "juv_other_count"]
    cat = [c for c in ["sex", "race", "c_charge_degree", "age_cat"] if c in df.columns]
    X = onehot(df[feats + cat])
    return X.values.astype(float), y


LOADERS = {
    "credit_risk": load_credit_risk,
    "taiwan": load_taiwan,
    "corporate": load_corporate,
    "adult": load_adult,
    "compas": load_compas,
}


# ---- IGSI estimator and baselines ------------------------------------------
def rank_cols(X):
    # empirical copula: uniformize each column to [0, 1] ranks
    return np.column_stack([rankdata(X[:, j]) / len(X) for j in range(X.shape[1])])


def igsi_d(X, y, n_proj=150, bins=128, copula=True, seed=0):
    # Integral-geometric separability index: random 1D projections, overlap on
    # rank-binned projected scores, averaged over directions. copula=True ranks
    # each coordinate first (monotone-invariant). Higher = better separated.
    rng = np.random.default_rng(seed)
    Z = rank_cols(X) if copula else StandardScaler().fit_transform(X)
    d = Z.shape[1]
    edges = np.linspace(0, 1, bins + 1)
    mix = np.empty(n_proj)
    for m in range(n_proj):
        th = rng.standard_normal(d)
        th /= np.linalg.norm(th)
        s = Z @ th
        r = rankdata(s) / len(s)
        s0, s1 = r[y == 0], r[y == 1]
        h0, _ = np.histogram(s0, edges)
        h1, _ = np.histogram(s1, edges)
        p0, p1 = h0 / h0.sum(), h1 / h1.sum()
        mix[m] = 1 - 0.5 * np.abs(p0 - p1).sum()
    return 1 - mix.mean()


def sliced_wass(X, y, n_proj=150, copula=True, seed=0):
    # mean 1D Wasserstein distance between class scores over random projections
    rng = np.random.default_rng(seed)
    Z = rank_cols(X) if copula else StandardScaler().fit_transform(X)
    d = Z.shape[1]
    vals = np.empty(n_proj)
    for m in range(n_proj):
        th = rng.standard_normal(d)
        th /= np.linalg.norm(th)
        s = Z @ th
        vals[m] = wasserstein_distance(s[y == 0], s[y == 1])
    return vals.mean()


def ks_stat(score, y):
    s1 = np.sort(score[y == 1])
    s0 = np.sort(score[y == 0])
    if len(s1) == 0 or len(s0) == 0:
        return 0.0
    grid = np.sort(np.concatenate([s0, s1]))
    c1 = np.searchsorted(s1, grid, side="right") / len(s1)
    c0 = np.searchsorted(s0, grid, side="right") / len(s0)
    return float(np.max(np.abs(c1 - c0)))


def auc_stat(score, y):
    return float(roc_auc_score(y, score))


def ratio_sample(Xg, Xb, rate, n, rng):
    # draw n rows with a target positive rate from the two class pools
    nb = max(int(round(n * rate)), 10)
    ng = n - nb
    gi = rng.choice(len(Xg), ng, replace=len(Xg) < ng)
    bi = rng.choice(len(Xb), nb, replace=len(Xb) < nb)
    X = np.vstack([Xg[gi], Xb[bi]])
    y = np.r_[np.zeros(ng), np.ones(nb)]
    return X, y
