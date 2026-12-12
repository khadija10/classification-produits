import numpy as np
import pandas as pd

from src.common.metrics import class_weights
from src.data.prepare import stratified_split


def fake(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    codes = np.array([10, 40, 50, 2583, 2905])
    p = np.array([0.05, 0.1, 0.15, 0.6, 0.1])
    return pd.DataFrame({
        "designation": [f"produit {i}" for i in range(n)], "description": None,
        "productid": np.arange(n) + 1000, "imageid": np.arange(n) + 5000,
        "prdtypecode": rng.choice(codes, size=n, p=p),
    })


CFG = {"seed": 42, "n_samples": 2000, "split": {"train": 0.7, "val": 0.15, "test": 0.15}}


def test_split_sizes_disjoint_and_stratified():
    df, codes = stratified_split(fake(), CFG)
    assert len(df) == 2000
    sizes = df["split"].value_counts()
    assert abs(sizes["train"] - 1400) <= 2 and abs(sizes["test"] - 300) <= 2
    assert df["productid"].is_unique
    share = df.groupby("split")["prdtypecode"].value_counts(normalize=True).unstack()
    assert (share.max() - share.min()).max() < 0.02          # mêmes proportions dans chaque split
    assert df["label"].between(0, len(codes) - 1).all()


def test_split_is_deterministic():
    a, _ = stratified_split(fake(), CFG)
    b, _ = stratified_split(fake(), CFG)
    assert a["productid"].tolist() == b["productid"].tolist()


def test_class_weights_favor_rare_classes():
    w = class_weights(np.array([0] * 90 + [1] * 10), 2, power=0.5)
    assert w[1] > w[0]
    assert np.isclose(w.mean(), 1.0)
