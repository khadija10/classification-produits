"""Exploration des données : distribution des classes, textes, descriptions vides.

Usage : python -m src.data.explore
Sorties : reports/figures/ (classes.png) et outputs/explore.json
"""
import json

import pandas as pd

from src.common.config import ROOT, load_config, resolve
from src.nlp.preprocess import build_text


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dcfg = load_config("configs/data.yaml")
    names = load_config("configs/classes.yaml")
    raw = resolve(dcfg["raw_dir"])
    full = pd.read_csv(raw / dcfg["x_file"], index_col=0).join(pd.read_csv(raw / dcfg["y_file"], index_col=0))
    sub = build_text(pd.read_csv(resolve(dcfg["processed_dir"]) / "split.csv"))
    figs = ROOT / "reports" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    vc = full["prdtypecode"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([f"{c} — {names[c]}" for c in vc.index], vc.values, color="#257de0", height=0.7)
    for i, v in enumerate(vc.values):
        ax.text(v + 60, i, f"{v / vc.sum():.1%}", va="center", fontsize=7)
    ax.set_xlabel("produits (jeu d'entraînement complet, 84 916)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("Distribution des 27 classes : rapport de 1 à 13 entre la plus rare et la plus fréquente", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "classes.png", dpi=160)
    plt.close(fig)

    raw_desc = sub["description"].fillna("")
    stats = {
        "n_full": len(full), "n_subset": len(sub),
        "imbalance_ratio": float(vc.max() / vc.min()), "rarest": int(vc.index[0]), "most_frequent": int(vc.index[-1]),
        "share_desc_missing_full": float(full["description"].isna().mean()),
        "share_desc_empty_after_cleaning": float(sub["desc_empty"].mean()),
        "share_desc_with_html": float(raw_desc.str.contains(r"<[a-zA-Z/][^>]*>", regex=True).mean()),
        "share_text_with_entities": float((sub["designation"].fillna("") + raw_desc).str.contains(r"&[#a-zA-Z0-9]+;", regex=True).mean()),
        "share_desc_equal_designation": float(((sub["description"].notna()) & sub["desc_empty"]).mean()),
        "designation_chars_median": float(sub["designation_clean"].str.len().median()),
        "description_chars_median_nonempty": float(sub.loc[~sub["desc_empty"], "description_clean"].str.len().median()),
        "text_chars_p95": float(sub["text"].str.len().quantile(0.95)),
        "desc_empty_by_class": sub.groupby("prdtypecode")["desc_empty"].mean().round(3).to_dict(),
    }
    out = resolve("outputs")
    out.mkdir(parents=True, exist_ok=True)
    (out / "explore.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps({k: v for k, v in stats.items() if k != "desc_empty_by_class"}, indent=2))


if __name__ == "__main__":
    main()
