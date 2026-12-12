import json

import numpy as np

from src.common.metrics import evaluate


def test_evaluate_writes_all_required_outputs(tmp_path):
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    res = evaluate(y, p, [10, 40, 50], tmp_path, "test")
    assert {"f1_weighted", "accuracy", "f1_macro"} <= set(res)
    assert np.isclose(res["accuracy"], 4 / 6)
    for f in ("metrics.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png"):
        assert (tmp_path / f).exists()
    assert json.loads((tmp_path / "metrics.json").read_text())["n_test"] == 6
