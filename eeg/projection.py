"""Two-stage ridge projection from pooled UBM tokens to band fractions."""

import numpy as np

REVISION = "ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769"


def fit(train, test, out, site, prior=None):
    z, y = train[:, :-3], train[:, -3:]
    if prior is None:
        mean, scale = z.mean(0), np.maximum(z.std(0), 1e-6)
        weights = np.zeros((z.shape[1] + 1, 3))
        weights[-1] = y.mean(0)
    else:
        with np.load(prior, allow_pickle=False) as base:
            if str(base["site"]) != site:
                raise ValueError("Mismatched electrode")
            mean, scale, weights = base["mean"], base["scale"], base["weights"]

    def design(z):
        return np.column_stack(((z - mean) / scale, np.ones(len(z))))

    x = design(z)
    held = design(test[:, :-3])
    actual = test[:, -3:]

    def score(w):
        return float(np.mean(abs(held @ w - actual)))

    before = score(weights)
    # Fit the residual with a ridge penalty around the preceding stage.
    penalty = np.eye(x.shape[1]) * len(x) * 0.5
    penalty[-1, -1] = 1.0
    weights += np.linalg.solve(x.T @ x + penalty, x.T @ (y - x @ weights))
    pred = np.clip(x @ weights, 0, 1)
    target = pred.mean(0)
    target /= target.sum()
    print(
        out,
        "train",
        len(x),
        "test",
        len(held),
        "prior MAE",
        before,
        "fitted MAE",
        score(weights),
        "train-mean baseline",
        abs(y.mean(0) - actual).mean(),
        flush=True,
    )
    np.savez(
        out,
        weights=weights,
        mean=mean,
        scale=scale,
        site=site,
        target=target,
        predictions=pred,
        revision=REVISION,
        source="public" if prior is None else "personal",
        train_n=len(x),
        test_n=len(held),
        mae=score(weights),
        prior_mae=before,
        baseline_mae=abs(y.mean(0) - actual).mean(),
        test_target=actual.mean(0),
    )
