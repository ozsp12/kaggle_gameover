"""Replay frozen season-validation candidates and the two selected predictors."""
from itertools import product

import numpy as np
from scipy.special import expit, logit


def combine(p, q, weight, mode):
    if weight == 0:
        return p
    if weight == 1:
        return q
    if mode == "arithmetic":
        return (1 - weight) * p + weight * q
    if mode != "logit":
        raise ValueError(mode)
    a, b = [logit(np.clip(x, 1e-12, 1 - 1e-12)) for x in (p, q)]
    return expit((1 - weight) * a + weight * b)


def scores(y, p):
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid forecast")
    v = np.clip(p, 1e-15, 1 - 1e-15)
    return np.mean((p - y)**2), -np.log(np.where(y == 1, v, 1 - v)).mean()


def grid(bases, cols):
    for k in bases:
        yield k, "base", 0, "base"
        for w in (.1, .2, .3, .4, .5, .75, 1.):
            if w == 1 and k == 5:
                continue
            for mode, name in product(["arithmetic", "logit"] if w < 1 else ["arithmetic"], cols):
                yield k, name, w, mode


def select(validation):
    y = validation.actual.to_numpy()
    bases = {k: validation[f"base{k}"].to_numpy() for k in (4, 5)}
    cols = validation.drop(columns=["div", "base4", "base5", "actual"]).dropna(axis=1, how="all")
    limit = scores(y, bases[4])[1]
    candidates = {}
    for k, name, w, mode in grid(bases, cols):
        aux = cols[name].to_numpy() if w else None
        brier, loss = scores(y, combine(bases[k], aux, w, mode))
        candidates[k, name, w, mode] = brier, loss, loss <= limit
    valid = [(*v[:2], int(t[2] > 0), t[0], t[2], t[1], t[3])
             for t, v in candidates.items() if v[2]]
    _, _, _, k, w, name, mode = min(valid)
    return (k, name, w, mode), candidates


def predict(game_id, r4, state, rule):
    """Probability for lower TeamID. Neither labels nor rival predictions enter here."""
    year, a, b = game_id.split("_")
    block = state[year]
    z = logit(r4)
    if a.startswith("1"):
        u, v = [np.asarray(block["style"][key]) for key in (a, b)]
        z += .009375 * (u[:8] @ v[8:] - v[:8] @ u[8:])
        q = expit(block["region"][a] - block["region"][b])
    else:
        z *= 1 + .225 * (block["reliable"][a] + block["reliable"][b])
        q = expit(np.dot(block["design"][game_id], state["full_win40"]))
    p = expit(np.clip(z, -10.6, 10.6))
    return p, q, combine(p, q, rule["weight"], rule["mode"])
