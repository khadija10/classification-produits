"""B1 — cartes d'attention du ViT par attention rollout (Abnar & Zuidema, 2020).

Pour chaque couche : moyenne des têtes, ajout de l'identité (connexion résiduelle), normalisation
des lignes ; le produit des matrices de toutes les couches donne l'attention du token [CLS] vers
chaque patch 16x16. On compare avec l'attention de la seule dernière couche.

Usage : python -m src.vision.attention [--n 8]
Sorties : outputs/vision/vit/attention/ (attention_grid.png, attention_cases.csv)
"""
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor

from src.common.config import load_config, resolve
from src.vision.data import build_transforms
from src.vision.train import load_model


def rollout(attentions, discard_ratio=0.0):
    """attentions : tuple (couches) de tenseurs [1, têtes, T, T]. Renvoie une carte [T-1] (patchs)."""
    t = attentions[0].size(-1)
    result = torch.eye(t)
    for a in attentions:
        a = a[0].mean(0).float().cpu()
        if discard_ratio:
            flat = a.flatten()
            k = int(flat.numel() * discard_ratio)
            idx = flat.topk(k, largest=False).indices
            idx = idx[idx != 0]                          # ne jamais supprimer CLS->CLS
            flat[idx] = 0
            a = flat.view(t, t)
        a = a + torch.eye(t)
        a = a / a.sum(-1, keepdim=True)
        result = a @ result
    return result[0, 1:]


def to_grid(v):
    g = int(np.sqrt(v.numel()))
    m = v.reshape(g, g).numpy()
    return (m - m.min()) / (m.max() - m.min() + 1e-8)


def select_cases(pred, n):
    """Moitié de cas corrects (confiance élevée, classes variées), moitié d'erreurs confiantes."""
    ok = pred[pred["pred"] == pred["label"]].sort_values("confidence", ascending=False).drop_duplicates("label")
    ko = pred[pred["pred"] != pred["label"]].sort_values("confidence", ascending=False).drop_duplicates("label")
    return pd.concat([ok.head(n // 2).assign(kind="correct"), ko.head(n - n // 2).assign(kind="erreur")])


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vision.yaml")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--discard", type=float, default=0.9, help="part des attentions faibles supprimées (rollout filtré)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(cfg["data_config"])
    proc = resolve(dcfg["processed_dir"])
    vdir = resolve(cfg["output_dir"]) / "vit"
    out = vdir / "attention"
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(vdir / "test_predictions.csv")
    codes = sorted(pd.read_csv(proc / "split.csv")["prdtypecode"].unique().tolist())
    ck = cfg["models"]["vit"]["checkpoint"]
    model = load_model(ck, len(codes), codes)
    model.load_state_dict(torch.load(vdir / "best.pt", map_location="cpu"))
    model.eval()
    ip = AutoImageProcessor.from_pretrained(ck)
    _, t_eval = build_transforms(cfg, ip.image_mean, ip.image_std)
    size = cfg["common"]["image_size"]

    cases = select_cases(pred, args.n)
    fig, axes = plt.subplots(len(cases), 4, figsize=(9, 2.35 * len(cases)))
    for i, r in enumerate(cases.itertuples()):
        img = Image.open(proc / "images" / r.image_file).convert("RGB")
        x = t_eval(img).unsqueeze(0)
        with torch.no_grad():
            o = model(pixel_values=x, output_attentions=True)
        maps = {"rollout": to_grid(rollout(o.attentions)),
                "rollout filtré": to_grid(rollout(o.attentions, args.discard)),
                "dernière couche": to_grid(o.attentions[-1][0].mean(0)[0, 1:].float())}
        shown = np.asarray(img.resize((size, size), Image.BICUBIC)) if img.size[0] == img.size[1] else \
            np.asarray(_center(img, size))
        axes[i, 0].imshow(shown)
        axes[i, 0].set_title(f"{r.kind} — réel {r.prdtypecode} / prédit {r.pred_code} ({r.confidence:.0%})", fontsize=7, loc="left")
        for j, (k, m) in enumerate(maps.items(), start=1):
            up = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) / 255
            axes[i, j].imshow(shown)
            axes[i, j].imshow(up, cmap="inferno", alpha=0.55)
            if i == 0:
                axes[i, j].set_title(k, fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "attention_grid.png", dpi=130)
    cases.to_csv(out / "attention_cases.csv", index=False)
    print("ok", out)


def _center(img, size):
    from torchvision import transforms as T

    return T.CenterCrop(size)(T.Resize(size, interpolation=T.InterpolationMode.BICUBIC)(img))


if __name__ == "__main__":
    main()
