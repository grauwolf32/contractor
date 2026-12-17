"""Trusted numerical code. Run in the pinned math image on plain numbers only."""

import json
import sys
import warnings


def estimate(data):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    warnings.simplefilter("error", ConvergenceWarning)
    x, y = np.array(data["train"], dtype=float), np.array(data["labels"], dtype=int)
    test = np.array(data["test"], dtype=float)
    k = data["components"]
    if set(y) != {0, 1} or not 2 <= k <= 4 or not k <= x.shape[1] <= k + 2:
        raise ValueError("invalid training sample")
    result = {"frequency": [float(y.mean())] * len(test)}
    columns = {f"single{i + 1}": [i] for i in range(k)}
    columns["joint"] = list(range(k))
    columns["full"] = list(range(x.shape[1]))
    for key, idx in columns.items():
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1,
                solver="lbfgs",
                max_iter=1000,
                fit_intercept=True,
                class_weight=None,
                l1_ratio=0,
            ),
        )
        model.fit(x[:, idx], y)
        result[key] = model.predict_proba(test[:, idx])[:, 1].tolist()
    return result


if __name__ == "__main__":
    print(json.dumps(estimate(json.load(sys.stdin)), allow_nan=False))
