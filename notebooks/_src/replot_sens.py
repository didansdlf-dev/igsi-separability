# Regenerate the sensitivity/PSI figure with a capped y-axis so the benchmark
# bars are legible (PSI's benign response is far off-scale and annotated).
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 600,
                     "font.family": "serif", "axes.edgecolor": "black",
                     "axes.linewidth": 0.8})
GREY = sns.color_palette("Greys", n_colors=6)
TAB = os.path.join("..", "results", "tables")
FIG = os.path.join("..", "results", "figures")

s = pd.read_csv(os.path.join(TAB, "09_sensitivity_psi.csv"))
STATS = ["IGSI-D", "KS", "AUC", "PSI"]
benign = [s[s.statistic == k]["benign_resp"].mean() for k in STATS]
malign = [s[s.statistic == k]["malign_resp"].mean() for k in STATS]

fig, ax = plt.subplots(figsize=(5.4, 3.6))
xs = np.arange(len(STATS)); w = 0.38
CAP = 3.0
benign_c = [min(v, CAP) for v in benign]
malign_c = [min(v, CAP) for v in malign]
ax.bar(xs - w/2, benign_c, width=w, color=GREY[2], edgecolor="black",
       linewidth=0.7, label="benign drift (want low)")
ax.bar(xs + w/2, malign_c, width=w, color=GREY[5], edgecolor="black",
       linewidth=0.7, label="malign drift (want high)")
# annotate off-scale bars with their true value
for i, (b, m) in enumerate(zip(benign, malign)):
    if b > CAP:
        ax.text(xs[i] - w/2, CAP + 0.02, f"{b:.0f}", ha="center", va="bottom",
                fontsize=7)
    if m > CAP:
        ax.text(xs[i] + w/2, CAP + 0.02, f"{m:.0f}", ha="center", va="bottom",
                fontsize=7)
ax.set_xticks(xs); ax.set_xticklabels(["IGSI", "KS", "AUC", "PSI"])
ax.set_ylabel("mean relative response")
ax.set_ylim(0, CAP + 0.4)
ax.legend(frameon=False, loc="upper center")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, "08_sensitivity_psi." + ext), dpi=600,
                bbox_inches="tight")
plt.close(fig)
print("replotted")
