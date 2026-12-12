"""B2 — sélection des 20 textes mal classés à commenter (modèle transformer par défaut).

Même règle que pour B1 : paires de confusion les plus fréquentes, erreur la plus confiante de chaque
paire, puis erreurs confiantes restantes. Indique la prédiction de la baseline TF-IDF.

Usage : python -m src.nlp.errors [--model camembert] [--n 20]
Sortie : outputs/nlp/<model>/errors/errors.csv
"""
import argparse

import pandas as pd

from src.common.config import load_config, resolve
from src.vision.errors import pick_errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nlp.yaml")
    ap.add_argument("--model", default="camembert")
    ap.add_argument("--other", default="tfidf")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    root = resolve(load_config(args.config)["output_dir"])
    pred = pd.read_csv(root / args.model / "test_predictions.csv")
    if "confidence" not in pred.columns:
        pred["confidence"] = pred["score_margin"]
    other = root / args.other / "test_predictions.csv"
    if other.exists():
        o = pd.read_csv(other).set_index("row_id")
        pred[f"{args.other}_pred_code"] = pred["row_id"].map(o["pred_code"])
    sel = pick_errors(pred, args.n)
    sel.insert(0, "n", range(1, len(sel) + 1))
    sel["description_clean"] = sel["description_clean"].fillna("").str.slice(0, 300)
    out = root / args.model / "errors"
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "errors.csv", index=False)
    with pd.option_context("display.max_colwidth", 90, "display.width", 250):
        print(sel[["n", "prdtypecode", "pred_code", "confidence", "pair_count", "designation_clean"]].to_string())


if __name__ == "__main__":
    main()
