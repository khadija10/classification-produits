"""Figures partagées par les rapports B1 et B2."""
import numpy as np
import pandas as pd

from reports.common import PAL, TXT, plt, png


def per_class_f1(per_a, per_b, name_a, name_b, names, title):
    """Barres horizontales appariées du F1 par classe, classes triées par F1 du meilleur modèle."""
    a = per_a.set_index("prdtypecode")["f1"]
    b = per_b.set_index("prdtypecode")["f1"]
    order = b.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.barh(y - 0.2, a.loc[order], height=0.38, color=PAL[0], label=name_a)
    ax.barh(y + 0.2, b.loc[order], height=0.38, color=PAL[1], label=name_b)
    for i, c in enumerate(order):
        ax.text(max(a[c], b[c]) + 0.01, i, f"{b[c]:.2f}", va="center", fontsize=6.5, color=TXT)
    ax.set_yticks(y, [f"{c} {names[c][:34]}" for c in order], fontsize=7)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1-score sur le test (valeur affichée : " + name_b + ")")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", fontsize=9.5, color=TXT)
    return png(fig)


def learning_curves(hists, names, title):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
    for i, (h, n) in enumerate(zip(hists, names)):
        axes[0].plot(h["epoch"], h["val_loss"], marker="o", color=PAL[i], label=f"{n} — validation")
        axes[0].plot(h["epoch"], h["train_loss"], marker=".", linestyle="--", color=PAL[i], alpha=0.6, label=f"{n} — entraînement")
        axes[1].plot(h["epoch"], h["val_f1_weighted"], marker="o", color=PAL[i], label=n)
        best = h["val_f1_weighted"].idxmax()
        axes[1].annotate(f"{h.loc[best, 'val_f1_weighted']:.3f}", (h.loc[best, "epoch"], h.loc[best, "val_f1_weighted"]),
                         textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    axes[0].set_title("Perte (entraînement : pondérée et lissée)", loc="left", fontsize=9)
    axes[1].set_title("F1 pondéré de validation", loc="left", fontsize=9)
    axes[0].legend(fontsize=6.5, frameon=False)
    axes[1].legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.set_xlabel("epoch")
    fig.suptitle(title, fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    return png(fig)


def top_confusions(cm_csv, k=8):
    cm = pd.read_csv(cm_csv, index_col=0)
    cm.columns = cm.columns.astype(int)
    rows = []
    for t in cm.index:
        for p in cm.columns:
            if t != p and cm.loc[t, p] > 0:
                rows.append((t, p, int(cm.loc[t, p]), cm.loc[t, p] / cm.loc[t].sum()))
    return sorted(rows, key=lambda r: -r[2])[:k]
