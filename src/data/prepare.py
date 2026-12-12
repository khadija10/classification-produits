"""Préparation des données communes à B1 et B2.

1. Lit X_train / Y_train (jeu d'entraînement étiqueté uniquement).
2. Tire un sous-échantillon stratifié de `n_samples` produits.
3. Découpe ce sous-échantillon en train / val / test, de façon stratifiée.
4. Redimensionne les images correspondantes (côté max `image_size`) depuis images.zip.

Le fichier data/processed/split.csv est LA référence du découpage, identique pour B1 et B2.

Usage : python -m src.data.prepare [--config configs/data.yaml] [--no-images]
"""
import argparse
import io
import json
import zipfile

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.common.config import load_config, resolve


def load_raw(cfg):
    raw = resolve(cfg["raw_dir"])
    x = pd.read_csv(raw / cfg["x_file"], index_col=0)
    y = pd.read_csv(raw / cfg["y_file"], index_col=0)
    df = x.join(y)
    assert df["prdtypecode"].notna().all(), "étiquettes manquantes"
    return df


def stratified_split(df, cfg):
    """Sous-échantillon stratifié puis découpage train/val/test stratifié."""
    seed, n = cfg["seed"], cfg["n_samples"]
    if n and n < len(df):
        df, _ = train_test_split(df, train_size=n, stratify=df["prdtypecode"], random_state=seed)
    s = cfg["split"]
    train, rest = train_test_split(df, train_size=s["train"], stratify=df["prdtypecode"], random_state=seed)
    val, test = train_test_split(rest, train_size=s["val"] / (s["val"] + s["test"]),
                                 stratify=rest["prdtypecode"], random_state=seed)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    codes = sorted(out["prdtypecode"].unique())
    out["label"] = out["prdtypecode"].map({c: i for i, c in enumerate(codes)})
    out["image_file"] = out["productid"].astype(str) + ".jpg"
    return out.reset_index(names="row_id"), codes


def resize_images(df, cfg, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    size, q = cfg["image_size"], cfg["jpeg_quality"]
    with zipfile.ZipFile(resolve(cfg["raw_dir"]) / cfg["images_zip"]) as z:
        for i, r in enumerate(df.itertuples()):
            target = out_dir / r.image_file
            if target.exists():
                continue
            name = f"{cfg['images_prefix']}image_{r.imageid}_product_{r.productid}.jpg"
            img = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            img.thumbnail((size, size), Image.BICUBIC)
            img.save(target, "JPEG", quality=q)
            if i % 5000 == 0:
                print(f"  images : {i}/{len(df)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    full = load_raw(cfg)
    df, codes = stratified_split(full, cfg)
    out = resolve(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "split.csv", index=False)
    stats = {
        "n_full": len(full), "n_subset": len(df), "n_classes": len(codes), "classes": [int(c) for c in codes],
        "split_counts": df["split"].value_counts().to_dict(),
        "class_share_full": (full["prdtypecode"].value_counts(normalize=True).sort_index().round(5)).to_dict(),
        "class_share_subset": (df["prdtypecode"].value_counts(normalize=True).sort_index().round(5)).to_dict(),
        "empty_description_share": float(full["description"].isna().mean()),
    }
    stats = json.loads(json.dumps(stats, default=str))
    (out / "split_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"{len(full)} produits -> sous-échantillon {len(df)} ; {stats['split_counts']}")
    if not args.no_images:
        resize_images(df, cfg, out / "images")
    print("ok", out)


if __name__ == "__main__":
    main()
