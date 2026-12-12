"""B2 — baseline TF-IDF (mots + caractères) et modèle linéaire, C choisi sur la validation.

Usage : python -m src.nlp.baseline [--config configs/nlp.yaml]
Sorties : outputs/nlp/tfidf/ (metrics.json, per_class.csv, confusion_matrix.*, test_predictions.csv,
          top_terms.csv, grid.csv)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from src.common.config import load_config, resolve, set_seed
from src.common.metrics import evaluate
from src.nlp.preprocess import build_text


def make_model(kind, C, cw, seed):
    if kind == "logreg":
        return LogisticRegression(C=C * 10, class_weight=cw, max_iter=3000, random_state=seed)
    return LinearSVC(C=C, class_weight=cw, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nlp.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(cfg["data_config"])
    b = cfg["baseline"]
    set_seed(dcfg["seed"])
    df = build_text(pd.read_csv(resolve(dcfg["processed_dir"]) / "split.csv"))
    codes = sorted(df["prdtypecode"].unique().tolist())
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    out = resolve(cfg["output_dir"]) / "tfidf"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    vw = TfidfVectorizer(ngram_range=tuple(b["word_ngrams"]), min_df=b["min_df"], max_features=b["max_features_word"],
                         sublinear_tf=b["sublinear_tf"], token_pattern=r"(?u)\b\w\w+\b")
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(b["char_ngrams"]), min_df=b["min_df"],
                         max_features=b["max_features_char"], sublinear_tf=b["sublinear_tf"])
    head = lambda d: d["text_tfidf"].str.slice(0, b["char_max_chars"])  # noqa: E731  (borne la mémoire)
    Xtr = hstack([vw.fit_transform(tr["text_tfidf"]), vc.fit_transform(head(tr))]).tocsr()
    Xva = hstack([vw.transform(va["text_tfidf"]), vc.transform(head(va))]).tocsr()
    Xte = hstack([vw.transform(te["text_tfidf"]), vc.transform(head(te))]).tocsr()
    print(f"TF-IDF : {Xtr.shape[1]} variables ({len(vw.vocabulary_)} mots/bigrammes, {len(vc.vocabulary_)} n-grammes de car.)")

    grid = []
    for kind in b["models"]:
        for C in b["C_grid"]:
            m = make_model(kind, C, b["class_weight"], dcfg["seed"]).fit(Xtr, tr["label"])
            f = f1_score(va["label"], m.predict(Xva), average="weighted")
            grid.append({"model": kind, "C": C, "val_f1_weighted": f})
            print(f"  {kind} C={C}: F1 val {f:.4f}", flush=True)
    grid = pd.DataFrame(grid)
    grid.to_csv(out / "grid.csv", index=False)
    best = grid.loc[grid["val_f1_weighted"].idxmax()]
    model = make_model(best["model"], best["C"], b["class_weight"], dcfg["seed"]).fit(Xtr, tr["label"])
    fit_s = time.time() - t0

    pred = model.predict(Xte)
    scores = model.decision_function(Xte)
    tp = te[["row_id", "productid", "prdtypecode", "label", "designation_clean", "description_clean", "desc_empty", "n_chars"]].copy()
    tp["pred"], tp["pred_code"] = pred, [codes[p] for p in pred]
    tp["score_margin"] = np.sort(scores, axis=1)[:, -1] - np.sort(scores, axis=1)[:, -2]
    tp.to_csv(out / "test_predictions.csv", index=False)

    # termes les plus discriminants : plus forts coefficients positifs de chaque classe (partie « mots »)
    names = np.array(vw.get_feature_names_out().tolist() + vc.get_feature_names_out().tolist())
    nw = len(vw.vocabulary_)
    rows = []
    for k, code in enumerate(codes):
        coef = model.coef_[k]
        for part, sl in (("mots", slice(0, nw)), ("caractères", slice(nw, None))):
            idx = np.argsort(-coef[sl])[: b["top_terms"]] + (0 if part == "mots" else nw)
            rows += [{"prdtypecode": code, "type": part, "rank": r + 1, "term": names[i], "coef": float(coef[i])}
                     for r, i in enumerate(idx)]
    pd.DataFrame(rows).to_csv(out / "top_terms.csv", index=False)

    res = evaluate(te["label"].to_numpy(), pred, codes, out, "B2 TF-IDF + " + best["model"], extra={
        "best_model": best["model"], "best_C": float(best["C"]), "val_f1_weighted": float(best["val_f1_weighted"]),
        "n_features": int(Xtr.shape[1]), "fit_seconds_total": round(fit_s, 1),
        "f1_weighted_desc_empty": float(f1_score(tp.loc[tp.desc_empty, "label"], tp.loc[tp.desc_empty, "pred"], average="weighted")),
        "f1_weighted_desc_present": float(f1_score(tp.loc[~tp.desc_empty, "label"], tp.loc[~tp.desc_empty, "pred"], average="weighted")),
    })
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
