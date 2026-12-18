"""Offline validation, score replay and stratified paired resampling."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import predict, select

ROOT = Path(__file__).resolve().parents[2] / "assets" / "march"


def read(name):
    return pd.read_csv(ROOT / name, float_precision="round_trip")


def load(name):
    return json.loads((ROOT / name).read_text())


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def validation(rules):
    v = read("validation.csv.gz").set_index("ID")
    pool = read("sport_validation.csv")
    table = read("selection.csv")
    assert len(v) == 629 and v.index.is_unique
    assert set(v.index.str[:4]) == {"2019", "2021", "2022", "2023", "2024"}
    for s, rule in rules.items():
        candidates = pool[(pool.division == s) & pool.admissible]
        best = candidates.sort_values(["brier", "logloss"]).iloc[0]
        assert best.candidate == {"M": "style-half", "W": "reliable"}[s]
        chosen, tested = select(v[v["div"] == s])
        assert chosen == (rule["base"], rule["component"], rule["weight"], rule["mode"])
        assert chosen[0] == 5 and chosen[1] == {"M": "price_region0", "W": "full_win40"}[s]
        ref = table[table.division == s]
        assert len(tested) == len(ref) == rule["n_candidates"]
        close(tested[chosen][:2], [rule["Brier"], rule["logloss"]])
        for row in ref.itertuples():
            close(tested[row.base, row.component, row.weight, row.mode],
                  [row.Brier, row.logloss, row.eligible])
        print(f"{s} validation: {len(tested)} candidates, Brier {tested[chosen][0]:.9f}")


def paired(loss, divisions, year, expected):
    rng = np.random.Generator(np.random.PCG64(year * 1000 + 1))
    scores = np.zeros((200_000, 3))
    for lo in range(0, len(scores), 2500):
        for group in ("M", "W"):
            pos = np.flatnonzero(divisions == group)
            assert len(pos) == 63
            idx = pos[rng.integers(0, 63, size=(2500, 63))]
            scores[lo:lo+2500] += loss[idx].sum(1) / 126.
    for key, i, j in [("R4_champ", 1, 0), ("R5_champ", 2, 0), ("R5_R4", 2, 1)]:
        d = scores[:, i] - scores[:, j]
        low, high = np.quantile(d, [.025, .975])
        wins = int((d < -1e-12).sum())
        ties = int((np.abs(d) <= 1e-12).sum())
        freq = (wins + .5 * ties) / len(d)
        ref = expected[key]
        assert (wins, ties) == (ref["wins"], ref["tie"])
        close([freq, low, high, np.mean(loss[:, i] - loss[:, j])],
              [ref[k] for k in ("freq", "low", "high", "delta")])


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain all checks.")
    rules = load("rules.json")
    validation(rules)
    state = load("state.json")
    scores = load("scores.json")
    games = read("games.csv")
    assert games.ID.is_unique and len(games) == 252
    for year in ("2025", "2026"):
        ref = scores[year]
        d = games[games.ID.str.startswith(year + "_")]
        assert len(d) == 126 and set(d.actual) == {0, 1}
        forecast = [predict(t.ID, t.r4, state, rules[t.div]) for t in d.itertuples()]
        close(forecast, d[["core", "aux", "r5"]].to_numpy())
        r4, r5 = ((d[k].to_numpy() - d.actual.to_numpy())**2 for k in ("r4", "r5"))
        rival = r5 - d.delta_public.to_numpy()
        assert np.all((rival >= -1e-15) & (rival <= 1))
        losses = np.column_stack([rival, r4, r5])
        close(losses.mean(0), [ref["public"]["brier_public"], ref["previous"], ref["Brier"]])
        paired(losses, d["div"].to_numpy(), int(year), ref["paired"])
        print(f"{year} R4 {r4.mean():.9f} R5 {r5.mean():.9f} bootstrap OK")


if __name__ == "__main__":
    main()
