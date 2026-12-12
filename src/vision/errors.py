"""B1 — sélection et planche des 20 images mal classées à commenter.

Sélection : les paires (réel -> prédit) les plus fréquentes dans la matrice de confusion du ViT,
puis, dans chaque paire, l'erreur la plus confiante ; complétée par les erreurs les plus confiantes
restantes. On indique aussi si la baseline ResNet-50 s'est trompée sur la même image.

Usage : python -m src.vision.errors [--model vit] [--n 20]
Sorties : outputs/vision/<model>/errors/ (errors.csv, errors_grid.png)
"""
import argparse

import pandas as pd
from PIL import Image

from src.common.config import load_config, resolve


def pick_errors(pred, n, per_pair=1):
    ko = pred[pred["pred"] != pred["label"]].copy()
    pairs = ko.groupby(["prdtypecode", "pred_code"]).size().sort_values(ascending=False)
    chosen = []
    for (t, p), _ in pairs.items():
        sub = ko[(ko["prdtypecode"] == t) & (ko["pred_code"] == p)].sort_values("confidence", ascending=False)
        chosen.append(sub.head(per_pair))
        if sum(len(c) for c in chosen) >= n:
            break
    sel = pd.concat(chosen).head(n)
    if len(sel) < n:
        sel = pd.concat([sel, ko.drop(sel.index).sort_values("confidence", ascending=False).head(n - len(sel))])
    sel = sel.copy()
    sel["pair_count"] = [int(pairs[(t, p)]) for t, p in zip(sel["prdtypecode"], sel["pred_code"])]
    return sel


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vision.yaml")
    ap.add_argument("--model", default="vit")
    ap.add_argument("--other", default="resnet50")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc = resolve(load_config(cfg["data_config"])["processed_dir"])
    root = resolve(cfg["output_dir"])
    pred = pd.read_csv(root / args.model / "test_predictions.csv")
    other_path = root / args.other / "test_predictions.csv"
    if other_path.exists():
        other = pd.read_csv(other_path).set_index("row_id")
        pred[f"{args.other}_pred_code"] = pred["row_id"].map(other["pred_code"])
    split = pd.read_csv(proc / "split.csv").set_index("row_id")
    sel = pick_errors(pred, args.n)
    sel["designation"] = sel["row_id"].map(split["designation"]).str.slice(0, 120)
    out = root / args.model / "errors"
    out.mkdir(parents=True, exist_ok=True)
    sel.insert(0, "n", range(1, len(sel) + 1))
    sel.to_csv(out / "errors.csv", index=False)

    cols = 5
    rows = (len(sel) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.45 * rows))
    for ax, r in zip(axes.flat, sel.itertuples()):
        ax.imshow(Image.open(proc / "images" / r.image_file).convert("RGB"))
        extra = ""
        if f"{args.other}_pred_code" in sel.columns:
            o = getattr(r, f"{args.other}_pred_code")
            extra = f"\nResNet : {o}" + (" ✓" if o == r.prdtypecode else "")
        ax.set_title(f"#{r.n} réel {r.prdtypecode} → {r.pred_code} ({r.confidence:.0%}){extra}", fontsize=7)
        ax.axis("off")
    for ax in list(axes.flat)[len(sel):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "errors_grid.png", dpi=130)
    print(sel[["n", "prdtypecode", "pred_code", "confidence", "pair_count", "designation"]].to_string())


if __name__ == "__main__":
    main()
