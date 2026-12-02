# ---- experiment body: dataset summary + class-balance figure ---------------
rows = []
balances = {}
for name, fn in LOADERS.items():
    X, y = fn()
    rows.append({
        "dataset": name,
        "n": X.shape[0],
        "dimensions": X.shape[1],
        "positive_rate_pct": round(100 * y.mean(), 2),
        "n_positive": int(y.sum()),
    })
    balances[name] = 100 * y.mean()

summary = pd.DataFrame(rows).sort_values("n").reset_index(drop=True)
summary.to_csv(os.path.join(TAB_DIR, "dataset_summary.csv"), index=False)

# class-balance figure (greyscale, no title)
fig, ax = plt.subplots(figsize=(6, 3.2))
names = list(balances.keys())
vals = [balances[n] for n in names]
bars = ax.bar(names, vals, color=GREY[3], edgecolor="black", linewidth=0.8)
ax.set_ylabel("positive-class rate (%)")
ax.set_ylim(0, 50)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}",
            ha="center", va="bottom", fontsize=8)
plt.xticks(rotation=20)
save_fig(fig, "01_class_balance")

summary
