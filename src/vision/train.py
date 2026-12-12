"""B1 — fine-tuning d'un modèle image (baseline ResNet-50 ou ViT) puis évaluation sur le test.

Usage : python -m src.vision.train --model resnet50|vit [--config configs/vision.yaml] [--limit N]
Sorties : outputs/vision/<model>/ (best.pt, history.csv, metrics.json, per_class.csv,
          confusion_matrix.{csv,png}, test_predictions.csv, test_proba.npy)
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.common.config import load_config, resolve, set_seed
from src.common.metrics import class_weights, evaluate
from src.common.trainer import fit, plot_history, predict, softmax
from src.vision.data import ImageDataset, build_transforms

HEADS = {"resnet50": ["classifier"], "vit": ["classifier"]}


def load_model(checkpoint, n_classes, codes):
    return AutoModelForImageClassification.from_pretrained(
        checkpoint, num_labels=n_classes, ignore_mismatched_sizes=True,
        id2label={i: str(c) for i, c in enumerate(codes)}, label2id={str(c): i for i, c in enumerate(codes)},
        attn_implementation="eager" if "vit" in checkpoint else None,
    )


def forward(model, batch, device):
    x, y = batch
    return model(pixel_values=x.to(device, non_blocking=True)).logits, y.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet50", "vit"])
    ap.add_argument("--config", default="configs/vision.yaml")
    ap.add_argument("--limit", type=int, default=0, help="test rapide : nb max d'exemples par split")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0, help="remplace la taille de lot (ex. 8 sur un poste sans GPU)")
    ap.add_argument("--workers", type=int, default=-1, help="remplace num_workers (0 = chargement dans le processus principal)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.batch_size:
        cfg["common"]["batch_size"] = args.batch_size
    if args.workers >= 0:
        cfg["num_workers"] = args.workers
    dcfg = load_config(cfg["data_config"])
    mcfg, c = cfg["models"][args.model], cfg["common"]
    set_seed(dcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["amp"] and device.type == "cuda"

    proc = resolve(dcfg["processed_dir"])
    df = pd.read_csv(proc / "split.csv")
    codes = sorted(df["prdtypecode"].unique().tolist())
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        parts = {s: d.groupby("label", group_keys=False).head(max(1, args.limit // len(codes))) for s, d in parts.items()}
    out = resolve(cfg["output_dir"]) / args.model
    out.mkdir(parents=True, exist_ok=True)

    ip = AutoImageProcessor.from_pretrained(mcfg["checkpoint"])
    t_train, t_eval = build_transforms(cfg, ip.image_mean, ip.image_std)
    mk = lambda d, t, sh: torch.utils.data.DataLoader(  # noqa: E731
        ImageDataset(d, proc / "images", t), batch_size=c["batch_size"], shuffle=sh,
        num_workers=cfg["num_workers"], pin_memory=device.type == "cuda", drop_last=sh)
    tl, vl, te = mk(parts["train"], t_train, True), mk(parts["val"], t_eval, False), mk(parts["test"], t_eval, False)

    model = load_model(mcfg["checkpoint"], len(codes), codes)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {mcfg['checkpoint']} — {n_params / 1e6:.1f} M paramètres — device {device}")
    hist = fit(model, tl, vl, forward, device=device, epochs=args.epochs or c["epochs"], patience=c["patience"],
               lr_backbone=mcfg["lr_backbone"], lr_head=mcfg["lr_head"], head_names=HEADS[args.model],
               weight_decay=c["weight_decay"], warmup_ratio=c["warmup_ratio"],
               class_weights=class_weights(parts["train"]["label"].to_numpy(), len(codes), c["class_weight_power"]),
               label_smoothing=c["label_smoothing"], grad_clip=c["grad_clip"], amp=amp, ckpt_path=out / "best.pt")
    hist.to_csv(out / "history.csv", index=False)
    plot_history(hist, out / "history.png", f"B1 — {args.model}")

    logits, y = predict(model, te, forward, device, amp)
    proba = softmax(logits)
    pred = proba.argmax(1)
    np.save(out / "test_proba.npy", proba.astype(np.float32))
    tp = parts["test"][["row_id", "productid", "imageid", "image_file", "prdtypecode", "label"]].copy()
    tp["pred"], tp["pred_code"], tp["confidence"] = pred, [codes[p] for p in pred], proba.max(1)
    tp["p_true"] = proba[np.arange(len(y)), y]
    tp.to_csv(out / "test_predictions.csv", index=False)
    res = evaluate(y, pred, codes, out, f"B1 {args.model}", proba=proba, extra={
        "checkpoint": mcfg["checkpoint"], "params_millions": round(n_params / 1e6, 1),
        "best_epoch": int(hist.loc[hist["val_f1_weighted"].idxmax(), "epoch"]),
        "epochs_run": int(len(hist)), "train_seconds": float(hist["seconds"].sum())})
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
