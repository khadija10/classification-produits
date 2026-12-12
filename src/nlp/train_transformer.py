"""B2 — fine-tuning de CamemBERT sur désignation + description, puis évaluation sur le test.

Longueur : la désignation et la description sont encodées comme une paire de segments ;
`truncation="only_second"` tronque la description seulement, la désignation (la plus informative)
est toujours conservée. La distribution des longueurs en tokens est sauvegardée pour justifier max_length.
Déséquilibre : entropie croisée pondérée (fréquence^-0.5) + lissage des étiquettes.

Usage : python -m src.nlp.train_transformer [--config configs/nlp.yaml] [--limit N] [--epochs E]
Sorties : outputs/nlp/camembert/
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from src.common.config import load_config, resolve, set_seed
from src.common.metrics import class_weights, evaluate
from src.common.trainer import fit, plot_history, predict, softmax
from src.nlp.preprocess import build_text


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


def encode(tok, df, max_length):
    return tok(df["designation_clean"].tolist(), df["description_clean"].tolist(),
               truncation="only_second", max_length=max_length)


def length_stats(tok, df, max_length, out):
    full = tok(df["designation_clean"].tolist(), df["description_clean"].tolist(), truncation=False)
    lens = np.array([len(x) for x in full["input_ids"]])
    q = {f"p{p}": int(np.percentile(lens, p)) for p in (50, 75, 90, 95, 99)}
    stats = {**q, "mean": float(lens.mean()), "max": int(lens.max()), "max_length": max_length,
             "share_truncated": float((lens > max_length).mean()),
             "share_desc_empty": float(df["desc_empty"].mean())}
    (out / "token_lengths.json").write_text(json.dumps(stats, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.hist(np.minimum(lens, 1024), bins=64, color="#257de0")
    ax.axvline(max_length, color="#f47230", linestyle="--")
    ax.text(max_length + 10, ax.get_ylim()[1] * 0.85, f"max_length = {max_length}\n{stats['share_truncated']:.0%} tronqués",
            fontsize=8)
    ax.set_xlabel("longueur en tokens CamemBERT (désignation + description), plafonnée à 1 024")
    ax.set_ylabel("annonces (train)")
    fig.tight_layout()
    fig.savefig(out / "token_lengths.png", dpi=150)
    plt.close(fig)
    return stats


def forward(model, batch, device):
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    y = batch.pop("labels")
    return model(**batch).logits, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nlp.yaml")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0, help="remplace la taille de lot (ex. 8 sur un poste sans GPU)")
    ap.add_argument("--workers", type=int, default=-1, help="remplace num_workers")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(cfg["data_config"])
    c = cfg["transformer"]
    if args.batch_size:
        c["batch_size"] = args.batch_size
    if args.workers >= 0:
        c["num_workers"] = args.workers
    set_seed(dcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = c["amp"] and device.type == "cuda"

    df = build_text(pd.read_csv(resolve(dcfg["processed_dir"]) / "split.csv"))
    codes = sorted(df["prdtypecode"].unique().tolist())
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        parts = {s: d.groupby("label", group_keys=False).head(max(1, args.limit // len(codes))) for s, d in parts.items()}
    out = resolve(cfg["output_dir"]) / "camembert"
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(c["checkpoint"])
    print("longueurs :", length_stats(tok, parts["train"], c["max_length"], out))
    coll = DataCollatorWithPadding(tok)
    mk = lambda d, sh: torch.utils.data.DataLoader(  # noqa: E731
        TextDataset(encode(tok, d, c["max_length"]), d["label"].to_numpy()), batch_size=c["batch_size"],
        shuffle=sh, collate_fn=coll, num_workers=c["num_workers"], drop_last=sh)
    tl, vl, te = mk(parts["train"], True), mk(parts["val"], False), mk(parts["test"], False)

    model = AutoModelForSequenceClassification.from_pretrained(
        c["checkpoint"], num_labels=len(codes),
        id2label={i: str(k) for i, k in enumerate(codes)}, label2id={str(k): i for i, k in enumerate(codes)})
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{c['checkpoint']} — {n_params / 1e6:.1f} M paramètres — device {device}")
    hist = fit(model, tl, vl, forward, device=device, epochs=args.epochs or c["epochs"], patience=c["patience"],
               lr_backbone=c["lr_backbone"], lr_head=c["lr_head"], head_names=["classifier"],
               weight_decay=c["weight_decay"], warmup_ratio=c["warmup_ratio"],
               class_weights=class_weights(parts["train"]["label"].to_numpy(), len(codes), c["class_weight_power"]),
               label_smoothing=c["label_smoothing"], grad_clip=c["grad_clip"], amp=amp, ckpt_path=out / "best.pt")
    hist.to_csv(out / "history.csv", index=False)
    plot_history(hist, out / "history.png", "B2 — CamemBERT")

    logits, y = predict(model, te, forward, device, amp)
    proba = softmax(logits)
    pred = proba.argmax(1)
    np.save(out / "test_proba.npy", proba.astype(np.float32))
    tp = parts["test"][["row_id", "productid", "prdtypecode", "label", "designation_clean", "description_clean",
                        "desc_empty", "n_chars"]].copy()
    tp["pred"], tp["pred_code"], tp["confidence"] = pred, [codes[p] for p in pred], proba.max(1)
    tp["p_true"] = proba[np.arange(len(y)), y]
    tp.to_csv(out / "test_predictions.csv", index=False)
    from sklearn.metrics import f1_score

    m = tp["desc_empty"].to_numpy()
    res = evaluate(y, pred, codes, out, "B2 CamemBERT", proba=proba, extra={
        "checkpoint": c["checkpoint"], "params_millions": round(n_params / 1e6, 1), "max_length": c["max_length"],
        "best_epoch": int(hist.loc[hist["val_f1_weighted"].idxmax(), "epoch"]), "epochs_run": int(len(hist)),
        "train_seconds": float(hist["seconds"].sum()),
        "f1_weighted_desc_empty": float(f1_score(y[m], pred[m], average="weighted")),
        "f1_weighted_desc_present": float(f1_score(y[~m], pred[~m], average="weighted"))})
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
