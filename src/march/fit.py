"""R5 training kernels, restricted to the two selected specifications.

Inputs use the original experiment's column names. No network or file IO.
"""
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.special import expit
from scipy.stats import norm

def season(s, y, g, seeds):
    """Estimate pace-adjusted strengths from the regular-season game graph."""
    g = g[g.Season == y].copy()
    se = seeds[seeds.Season == y].set_index('TeamID').Seed
    ids = np.unique(np.r_[g.WTeamID, g.LTeamID, se.index])
    n = len(ids)
    a = np.searchsorted(ids, g.WTeamID)
    b = np.searchsorted(ids, g.LTeamID)
    assert g.DayNum.max() <= 132
    home = g.WLoc.map({'H': 1.0, 'A': -1.0, 'N': 0.0}).to_numpy()
    ot = g.NumOT.to_numpy()
    diff = (g.WScore - g.LScore).to_numpy()

    def x(name):
        return g[name].to_numpy(dtype=float)

    def count(a, w=1):
        return np.bincount(a, np.ones(len(a)) * w, minlength=n)

    def sum2(w):
        return count(a, w) + count(b, w)

    def sub(w):
        return count(a, w) - count(b, w)

    def link(a, b, v):
        return np.bincount(a * n + b, weights=v, minlength=n * n).reshape(n, n)

    def possessions(side):
        return x(side + 'FGA') + 0.475 * x(side + 'FTA') - x(side + 'OR') + x(side + 'TO')
    pace = (possessions('W') + possessions('L')) * 0.5
    pace = np.clip(pace / (1 + ot / 8.0), 42, 110)
    mean = np.median(pace)
    weights = 0.5 ** ((132 - x('DayNum')) / 63)
    weights = weights / weights.mean()
    n_games = sum2(1.0)
    cov = 3.25 if s == 'M' else 3.45
    target = np.where(ot > 0, 1.35, diff) * np.clip(mean / pace, 0.72, 1.35) - cov * home

    def powers(w, ridge=1.7):
        A = link(a, b, w)
        return np.diag(sum2(w) + ridge) - A - A.T

    def solve2(w, z, ridge=1.7):
        return solve(powers(w, ridge), sub(w * z), assume_a='pos', check_finite=False)

    def robust(z, w, ridge, scale):
        h = solve2(w, z, ridge)
        for _ in range(4):
            res = z - (h[a] - h[b])
            h = solve2(w / np.sqrt(1 + (res / scale) ** 2), z, ridge)
        return h
    plain = solve2(np.ones_like(weights), target, 1.35)
    robust0 = robust(target, weights, 0.82, 16)
    recent = robust(target, weights ** 2.0, 0.8, 15)
    shrink = 0.0
    for made, tries, pts, prior, k in [('FGM3', 'FGA3', 3, 340, 0.48), ('FTM', 'FTA', 1, 93, 0.63)]:
        wa = x('W' + tries)
        wb = x('L' + tries)
        u = x('W' + made)
        v = x('L' + made)
        avg = (u + v).sum() / (wa + wb).sum()
        total = count(a, wa) + count(b, wb)
        rate = (count(a, u) + count(b, v) + prior * avg) / (prior + total)
        shrink = shrink + k * pts * (u - wa * rate[a] - v + wb * rate[b])
    clean = target - shrink * np.clip(mean / pace, 0.72, 1.35) / (1 + ot / 8.0)
    adjusted = robust(clean, weights, 0.9, 14)
    pow_w = 0.34 + 1.1 * expit((np.minimum(plain[a], plain[b]) - np.quantile(plain, 0.7)) / 6.0)
    elite = robust(target - 0.4 * shrink, pow_w * weights, 0.51, 16)
    tight = robust(target, np.exp(-abs(plain[a] - plain[b]) / 25.0) * weights, 0.44, 17)
    v = robust0 / 6.3
    center = adjusted / 6.3
    for _ in range(8):
        p = expit(v[a] - v[b] + home * cov / 6.3)
        v += solve(powers(weights * p * (1 - p), 1.55), sub(weights * (1 - p)) - 1.55 * (v - center), assume_a='pos')
    residual = target - robust0[a] + robust0[b]
    var = (sum2(residual ** 2) + 18 * np.mean(residual ** 2)) / (n_games + 18)
    sd = np.sqrt(var / np.mean(var))
    escape = expit((plain[a] - plain[b] + cov * home) / 6.0)
    luck = sub(weights * (1 - escape)) / (2 + sum2(weights))
    avgpace = (sum2(pace) + 8 * mean) / (n_games + 8) / mean
    r = pd.DataFrame(dict(id=ids, year=y, plain=plain, robust=robust0, recent=recent, clean=adjusted, elite=elite, tight=tight, bt=v * 6.3, sd=sd, luck=luck, tempo=avgpace))
    r['seed'] = r.id.map(se).str[1:3].astype(float).fillna(17)
    r['designation'] = r.id.map(se).fillna('-')
    r['rank'] = r[['robust', 'clean', 'elite', 'tight', 'bt']].mean(1)
    r['pop'] = r['rank'].rank(pct=True)
    return r
ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

def mapping(f):
    zz = list(f.designation)
    assert len(zz) == 68
    return np.array([32 * 'WXYZ'.index(k[0]) + 2 * ORDER.index(int(k[1:3])) + int(k.endswith('b')) for k in zz])

def draw(score, slots):
    assert len(np.unique(slots)) == 68
    p = expit(score[:, None] - score[None, :])
    survive = np.ones(len(p))
    values = {}
    for t in range(7):
        idx = slots >> t
        meeting = idx[:, None] == idx[None, :] ^ 1
        q = p * meeting @ survive
        if t == 0:
            q[~meeting.any(axis=1)] = 1.0
        survive *= q
        np.testing.assert_allclose(survive.sum(), 2 ** (6 - t), rtol=0, atol=1e-08)
        if t in (4, 6):
            values['title' if t == 6 else 'region'] = survive.copy()
    return values

def invert(start, slots, data, stage, shrink):
    """Fit latent strengths so regional advancement matches implied probabilities."""
    h = start.copy()
    valid = np.isfinite(data)
    raw = 100.0 / (np.abs(data) + 100.0)
    raw = np.where(data < 0, 1 - raw, raw)
    assert valid.sum() >= 20 and np.all((raw[valid] > 0) & (raw[valid] < 1))
    tier = slots // 32 if stage == 'region' else slots * 0
    groups = [(tier == v) & valid for v in np.unique(tier)]
    for _ in range(22):
        pred = draw(h, slots)[stage]
        delta = np.zeros(len(pred))
        for g in groups:
            if g.sum() < 2:
                continue
            p = pred[g]
            targ = raw[g] * p.sum() / raw[g].sum()
            d = np.log(targ / p)
            z = np.clip((np.log10(raw[g]) + 4.3) / 2.3, 0.16, 1.0)
            elasticity = np.clip(-0.46 * np.log(p), 0.9, 5.0)
            u = np.clip(d / elasticity, -0.85, 0.85)
            delta[g] = z * (u - np.average(u, weights=z))
        h += 0.55 * (delta - shrink * (h - start))
    return h

def market_rating(frame, quotes):
    """Return fitted log-odds strengths for the teams in the men's field."""
    field = frame.loc[frame.seed <= 16]
    se = norm.ppf((17.8 - field.seed.to_numpy()) / 18.0) * 6.1
    rank = field['rank'].to_numpy()
    se += np.median(rank - se)
    start = (0.8 * rank + 0.2 * se) * 0.161
    values = quotes.set_index('TeamID').loc[field.id, 'region'].to_numpy()
    fitted = invert(start, mapping(field), values, 'region', 0.15)
    return pd.Series(fitted, index=field.id)

def style(f, g, yr):
    """Team exposure slopes and standardized profiles for the men’s model."""
    cut = 133
    assert g.DayNum.max() < cut <= 133 and (g.Season == yr).all()
    wi, li = [f.index.get_indexer(g[t + 'TeamID']) for t in 'WL']
    assert wi.min() >= 0 and li.min() >= 0
    G = len(g)
    n = len(f)
    home = g.WLoc.map({'N': 0.0, 'H': 1.0, 'A': -1.0}).to_numpy()

    def raw(k):
        return np.vstack([g[t + k].to_numpy(float) for t in 'WL'])

    def v(k):
        return f[k].to_numpy()
    x = v('overall')
    h = 3.1
    FGA, A3, M3, FT, FM, O, T = [raw(k) for k in ('FGA', 'FGA3', 'FGM3', 'FTA', 'FTM', 'OR', 'TO')]
    poss = np.clip((FGA - O + T + 0.46 * FT).mean(0), 48.0, 110.0)
    score = raw('Score')
    margin = (score[0] - score[1]) * np.where(g.NumOT == 0, 1.0, 0.0) * 70.0 / poss
    adv = h * home
    diff = margin - adv
    who = np.r_[wi, li]
    opp = np.r_[li, wi]
    d = np.arange(G)
    A = csr_matrix((np.r_[np.ones(G), -np.ones(G)], (np.r_[d, d], who)), shape=(G, n))

    def least(y, w, prior, scale):
        H = (A.T @ A.multiply(w[:, None])).toarray()
        H.flat[::n + 1] += scale
        return solve(H, A.T @ (y * w) + scale * prior, assume_a='pos', check_finite=False)

    def agg(a):
        return np.bincount(who, weights=a, minlength=n)

    def signed(a):
        return np.r_[a, -a]
    age = (cut - g.DayNum.to_numpy()).astype(float)
    fut = expit((x - 6.5) / 4.5)
    balance = 1 / (1 + (A @ x / 14.0) ** 2)
    shock = np.zeros(G)
    for shot, att, c, sh in ((M3, A3, 3, 125), (FM, FT, 1, 90)):
        rate = (agg(shot.ravel()) + sh * shot.sum() / att.sum()) / (agg(att.ravel()) + sh)
        unexpected = shot - rate[np.stack([wi, li])] * att
        shock += 70.0 / poss * c * (unexpected[0] - unexpected[1])
    table = {}
    quality = (fut[wi] + fut[li]) / 2
    p0 = x.copy()
    basew = 0.45 + 0.9 * quality
    for label, span, hw, sh, gamma, prior in [('all', 105.0, 0.1, 0.2, 0.2, 1.45), ('risk', 80.0, 0.35, 0.53, 0.7, 2.0), ('path', 44.0, 0.2, 0.42, 0.4, 2.3), ('premium', 80.0, 0.25, 0.32, 0.52, 1.6), ('press', 20.0, 0.07, 0.32, 0.21, 1.55), ('robust', 125.0, 0.07, 0.36, 0.15, 1.2)]:
        q = p0.copy()
        w = np.exp(-age / span) * (0.9 + hw * (home == 0)) * basew * (1.0 + gamma * balance)
        if label == 'premium':
            w *= 0.08 + 2.5 * fut[wi] * fut[li]
        if label == 'robust':
            w = basew
        w /= w.mean()
        y = diff - sh * shock
        for _ in range(2):
            e = y - A @ q
            active = w / (1.0 + (e / (13.0 if label == 'robust' else 20.0)) ** 2) ** 0.65
            if label in ('risk', 'press'):
                m = A @ q + adv
                prob = expit(m * 0.15)
                info = np.maximum(0.03, prob * (1.0 - prob))
                q = least((y * active + 0.9 * w * ((m - adv) * info + (1.0 - prob) / 0.15)) / (active + 0.9 * w * info), active + 0.9 * w * info, p0, prior)
            else:
                q = least(y, active, p0, prior)
        table[label] = q
    mu = x * 0.55 + np.mean(list(table.values()), axis=0) * 0.45
    obs = signed(diff)
    xop = mu[opp]
    exposure = mu[who] - xop
    valid = obs / (1.0 + np.abs(exposure) / 600.0)
    shock2 = signed(shock)
    perf = valid + xop
    resid = perf - mu[who]
    adjres = resid - 0.45 * shock2
    w1 = np.ones(len(obs))
    H = []
    B = []
    for tag in ('overall', 'apoints', 'dpoints', 'a3att', 'dturn', 'dreb', 'aftr', 'pace'):
        z = v(tag)
        z = (z - z.mean()) / max(0.05, z.std())
        H.append(z)
        B.append(agg(np.clip(adjres, -15.0, 15.0) * z[opp]) / (agg(w1 * z[opp] ** 2) + 12.0))
    return pd.DataFrame(np.stack(B + H, axis=1), index=f.index)


def reliability(f):
    """Consensus strength and Associated Press support for the women's field."""
    r = 0.5 * f.blend + 0.2 * f.overall + 0.3 * f.dynamic
    field = r.loc[f.seed <= 16].to_numpy()
    return expit((r - field.mean() - 1.35 * field.std()) * 0.5) * (0.38 + 0.62 * f.ap_pts_latest)


def design(f, a, b):
    """Women's logistic design. Pair order follows increasing TeamID."""
    def diff(key):
        x = f[key].to_numpy()
        return x[a] - x[b]

    def pairmean(key):
        x = f[key].to_numpy()
        return (x[a] + x[b]) / 2

    si = f.seed.to_numpy(int)
    block = np.array([0,1,2,3,4,4,3,2,1,1,2,3,4,4,3,2,1,5])
    region = f.designation.str[0].to_numpy()
    same = (region[a] == region[b]) & (block[si[a]] == block[si[b]])
    host = (si <= 4).astype(float)
    home = same * (host[a] - host[b])
    strength = diff("rank")
    se = 10 * norm.ppf((17.8 - si) / 18.0)
    se += np.median((f["rank"].to_numpy() - se)[si <= 16])
    pop = f["pop"].to_numpy() ** 5
    top = (si == 1).astype(float)
    return np.column_stack([
        strength / 10, (se[a] - se[b]) / 10, home,
        (diff("plain") - strength) / 4, (diff("clean") - strength) / 2,
        (diff("recent") - strength) / 3, (diff("bt") - strength) / 2,
        (diff("tight") - strength) / 2, (diff("elite") - strength) / 4,
        strength * (pairmean("sd") - 1), strength * (pairmean("tempo") - 1),
        diff("luck") * 10, np.sign(strength) * np.maximum(np.abs(strength) - 12, 0) / 12,
        pop[a] - pop[b], np.tanh(diff("seed") / 2), top[a] - top[b],
    ])


def fit_women(ratings, history):
    """Refit full_win40 for either 2025 or 2026, with a hard tournament cutoff."""
    from sklearn.linear_model import LogisticRegression

    inputs, outputs = [], []
    for year in range(2010, 2025):
        if year == 2020:
            continue
        f = ratings.loc[ratings.year == year].sort_values("id").reset_index(drop=True)
        games = history.loc[history.Season == year]
        ids = pd.Index(f.id)
        winner = ids.get_indexer(games.WTeamID)
        loser = ids.get_indexer(games.LTeamID)
        if min(winner.min(), loser.min()) < 0:
            raise ValueError("Unknown tournament participant")
        seeds = f.designation.str[:3].to_numpy()
        keep = seeds[winner] != seeds[loser]
        a = np.minimum(winner, loser)[keep]
        b = np.maximum(winner, loser)[keep]
        inputs.append(design(f, a, b))
        outputs.append((winner < loser)[keep])
    model = LogisticRegression(C=1/40, fit_intercept=False, max_iter=300, tol=1e-9)
    return model.fit(np.vstack(inputs), np.concatenate(outputs).astype(int)).coef_[0]
