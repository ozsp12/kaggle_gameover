"""Cross-fitted supervised rankers. The pre-existing R4 model is eligible only in post-hoc development comparisons."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import numpy as np, sys, resource, json, time, hashlib, csv, gc
from pathlib import Path
from scipy.special import expit, logit
from auc import Bias
from smooth import Smooth
from scipy.optimize import minimize
tic = time.time()

def report(*a):
    print(*a, 'elapsed', round(time.time() - tic, 2), 'rss', int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)
flags = set(sys.argv[1:])
assert not Path('frozen.txt').exists()
files = ['fold.npy', 'ids.npy', 'cv.npy', 'targets.npy', 'previous.npy', 'ext.npy', 'ling.npy', 'text_source.npy']
fold = np.load('fold.npy')
target = np.load('targets.npy', mmap_mode='r')[fold == 1]
y = target[:, 0] >= 0.5
g = target[:, 7:] >= 0.5
ids = np.load('ids.npy')[fold > 0]
dev = fold[fold > 0] == 1
a = np.flatnonzero(dev)
cv = np.load('cv.npy')[dev]
outside = np.flatnonzero(~dev)
test = fold[fold > 0] == 3
prev = np.load('previous.npy').astype('float64')
ext = np.load('ext.npy')
eligible = ~ext[dev]
assert len(a) == 90299 and len(outside) == 187523 and (ext[dev].sum() == 3) and (ext[test].sum() == 15)
metric = Bias(y, g)

def norm(v):
    h = v[dev]
    return (v - h.mean(0)) / np.maximum(h.std(0), 0.001)
scores = {}
store = {}
current = -1
chosen = ''
std = prev[dev].std()
offset = prev[dev].mean()

def check(name, v, cache=True):
    global current, best, chosen
    assert np.isfinite(v).all()
    u = norm(v.astype('float64'))
    u[ext] = (prev[ext] - offset) / std
    val = metric(u[dev])
    scores[name] = val
    if cache:
        store[name] = u
    if val > current:
        current = val
        best = u.copy()
        chosen = name
        report('best', name, val)
    return val
check('R4', prev)

def load(n):
    files.append(str(n))
    z = np.load(n, mmap_mode='r')
    assert np.isfinite(z).all() and len(z) == len(dev)
    return z

def pre(r, name):
    return load('../../r%d/jigsaw/%s.npy' % (r, name))

def mean(v):
    u = np.zeros_like(v[0])
    for r in v:
        u += r
    return u / len(v)

def build():
    cn = [pre(2, 'nn%d' % k) for k in (1, 2)]
    dn = [pre(2, 'dan%d' % k) for k in (1, 2)]
    cx = [pre(3, 'ctx%d' % k) for k in (1, 2)]
    ls = [pre(4, 'lstm%d' % k) for k in (1, 2, 3, 4)]
    p3 = pre(3, 'candidate')
    m = load('../../r4/minilm/minilm.npy')
    b = load('tiny1.npy')
    counters = [load('counter_' + n + '.npy') for n in ('mask', 'neutral', 'swap', 'abuse', 'rev')]
    multi = [load(n) for n in sorted(Path('.').glob('multi?.npy'))]
    ph = load('ph1.npy')
    assert len(multi) >= 1
    sparse = '../../r2/jigsaw/sparse.csv'
    files.append(sparse)
    t = np.loadtxt(sparse, delimiter=',', skiprows=1)
    assert np.array_equal(t[:, 0], ids)
    X = np.empty((len(dev), 215), 'float32', order='F')
    slots = []

    def add(name, v, scale=1.0, clip=6.0):
        h = norm(v.astype('float64')).clip(-clip, clip)
        X[:, len(slots)] = h * scale
        slots.append(name)
    prior = 0.6 * norm(p3) + 0.13 * norm(m[:, 0]) + 0.13 * norm(b[:, 0]) + 0.14 * norm(ls[-1][:, 0])
    add('anchor', prior)
    add('sparse', logit(t[:, 1].clip(1e-12, 1.0 - 1e-12)))
    add('input3', p3)
    family = dict(cnn=cn[-1], dan=dn[0], ctx=mean(cx), lstm=mean(ls), lstm4=ls[-1], mini=m, tiny=b, multi=mean(multi), mf=multi[-1], ph=ph)
    for k, h in family.items():
        add(k, h[:, 0])
        if k != 'mini':
            add(k + '_soft', h[:, 1], 0.68)
    for i, r in enumerate(multi):
        check('multi%d' % (i + 1), r[:, 0])
        add('m%d' % (i + 1), r[:, 0], 0.55)
    check('phrases', ph[:, 0])
    check('multi', family['multi'][:, 0])
    check('prior', prior)
    add('cnn1', cn[0][:, 0], 0.7)
    add('dan2', dn[1][:, 0], 0.7)
    add('ctx1', cx[0][:, 0], 0.7)
    for k in ['tiny', 'mini', 'lstm', 'multi', 'cnn', 'dan', 'ph']:
        r = family[k]
        for j in range(1 if k == 'mini' else 2, min(8, r.shape[1])):
            add(k + '_aux' + str(j), r[:, j], 0.22)
    split = [len(slots)]
    for j, c in enumerate(counters):
        add('cf%d' % j, c[:, 0] - ls[-1][:, 0], 0.13, 4)
        add('cf%dsoft' % j, c[:, 1] - ls[-1][:, 1], 0.13, 4)
    aux = family['multi'][:, 8:]
    add('group', aux[:, 0], 0.18)
    add('phgroup', ph[:, 10], 0.15)
    for j in [8, 9]:
        add('ph%d' % j, ph[:, j], 0.31)
    for j in range(1, 10):
        add('pres%d' % j, aux[:, j], 0.065, 4.0)
        add('prob%d' % j, expit(aux[:, j]), 0.065, 4.0)
    ling = np.load('ling.npy', mmap_mode='r')
    for j in list(range(0, 13)) + list(range(15, 19)) + [25, 26, 27, 28]:
        add('word%d' % j, ling[:, j], 0.07, 4.0)
    q = load('sentence.npy')
    add('full_main', q[:, 0], 0.65)
    add('full_delta', q[:, 0] - ls[-1][:, 0], 0.13, 4.0)
    add('full_soft', q[:, 1], 0.33)
    add('severity', q[:, 2], 0.25)
    add('severity_unquoted', q[:, 3], 0.23)
    for j in (4, 5, 6, 7, 8, 9, 10):
        add('segment%d' % j, q[:, j] - (0.7 * q[:, 0] + 0.3 * q[:, 1]), 0.12, 4.0)
    add('sent_count', q[:, 11], 0.15)
    add('length', q[:, 12], 0.15)
    for tag, base in [('cnn', cn[-1]), ('dan', dn[0])]:
        r = load('seg_' + tag + '.npy')
        add(tag + 'full', r[:, 0], 0.6)
        add(tag + 'outside', r[:, 0] - base[:, 0], 0.16, 4.0)
        add(tag + 'all_soft', r[:, 1], 0.32)
        add(tag + 'max', r[:, 2], 0.25)
        add(tag + 'cleanmax', r[:, 3], 0.21)
        for j in [4, 5, 6, 7, 8, 9, 10]:
            add(tag + '_delta' + str(j), r[:, j] - (0.7 * r[:, 0] + 0.3 * r[:, 1]), 0.095, 4.0)
    split.append(len(slots))
    for j in list(range(9)) + [25, 26]:
        add('baseword%d' % j, ling[:, j] * prior, 0.055, 4.0)
    for j in [0, 1, 3, 4]:
        add('gate%d' % j, (counters[j][:, 0] - ls[-1][:, 0]) * prior, 0.085, 4.0)
    for k in ['mini', 'tiny', 'lstm', 'multi', 'cnn', 'dan', 'ph']:
        v = norm(family[k][:, 0]) - prior
        add(k + '_nonlinear', v * prior, 0.15, 4.0)
        add(k + '_abs', np.abs(v), 0.09, 4.0)
        add(k + '_gate', v * expit(aux[:, 0]), 0.12, 4.0)
    assert len(slots) <= X.shape[1]
    split.append(len(slots))
    report('generated', X.shape, len(slots), split)
    return (X[:, :len(slots)], slots, split)
X, names, dims = build()
gc.collect()
report('direct scores', scores)

def mix(k1, k2, sizes=(0.15, 0.3, 0.5, 0.7, 0.85)):
    for v in sizes:
        check('%s+%s:%.3f' % (k1, k2, v), store[k1] * (1.0 - v) + store[k2] * v, False)
for k in list(store)[1:]:
    mix('R4', k, (0.05, 0.1, 0.2, 0.4, 0.7))

def calib(x, y, group, mode, penalty, rng):
    pos = []
    neg = []

    def sample(one, two, n):
        pos.append(rng.choice(np.flatnonzero(one), size=n))
        neg.append(rng.choice(np.flatnonzero(two), size=n))
    sample(y, ~y, 13500)
    for r in group.T:
        sample(y & r, ~y & r, 1500)
        sample(y & r, ~y & ~r, 1500)
        sample(y & ~r, ~y & r, 1500)
    diff = x[np.concatenate(pos)] - x[np.concatenate(neg)]

    def risk(w):
        z = diff @ w
        return (np.logaddexp(0, -z).mean() + 0.5 * penalty * (w @ w), -expit(-z) @ diff / len(diff) + penalty * w)
    fit = minimize(risk, np.zeros(x.shape[1]), method='L-BFGS-B', jac=True, options=dict(maxiter=90, ftol=1e-09))
    return (fit.x, fit.nit, -fit.fun)
coefs = {}

def run(name, term, sigma=0.33, penalty=0.012, seed=2221, warm=None):
    n = dims[term]
    u = X[:, :n]
    coef = []
    oof = np.zeros(len(dev))
    agg = np.zeros(n)
    delta = 0.0
    for k in range(4):
        tr = (cv != k) & eligible
        j = a[cv == k]
        xx = u[a[tr]].astype('float64')
        init = np.zeros(n)
        init[0] = 1.0
        if warm is not None:
            params = coefs[warm][k]
            t = np.array(params['weights']) / params['spread']
            assert len(t) <= len(init)
            init[0] = 0.0
            init[:len(t)] = t
        if sigma > 0:
            opt = Smooth(y[tr], g[tr], sigma)
            w, nit, s = opt.solve(xx, init, penalty)
        else:
            w, nit, s = calib(xx, y[tr], g[tr], sigma, penalty, np.random.default_rng(seed + k))
        h = xx @ w
        b = h.mean()
        st = h.std()
        oof[j] = (u[j] @ w - b) / st
        coef.append(dict(nit=int(nit), objective=float(s), weights=list(map(float, w)), offset=float(b), spread=float(st)))
        agg += w / st / 4.0
        delta += b / st / 4.0
        del xx
    coefs[name] = coef
    for r in np.array_split(outside, 10):
        oof[r] = u[r] @ agg - delta
    score = check(name, oof)
    mix('R4', name)
    report('fit', name, score)
smooth_models = [('s_mild', 1, 0.38, 0.008), ('s_hard', 1, 0.2, 0.012), ('s_wide', 2, 0.26, 0.009), ('s_tight', 2, 0.32, 0.023), ('s_base', 0, 0.3, 0.006), ('s_soft', 2, 0.55, 0.015)]
if '--short' in flags:
    smooth_models = smooth_models[:2]
for p in smooth_models:
    run(*p)
models = [x[0] for x in smooth_models]
check('smoothed', np.mean([store[k] for k in models], axis=0))
mix('R4', 'smoothed')
for args in [('rank1', 1, -1, 0.004, 4245), ('rank2', 2, -1, 0.013, 9271), ('rank3', 0, -1, 0.002, 7039)]:
    run(*args)
check('ranking', np.mean([store[k] for k in ['rank1', 'rank2', 'rank3']], axis=0))
mix('R4', 'ranking')
for k in models + ['smoothed']:
    for j in ('rank1', 'ranking'):
        mix(k, j, (0.18, 0.4, 0.65))
check('joint', 0.5 * store['ranking'] + 0.5 * store['smoothed'])
mix('R4', 'joint')
for name, width, reg in [('flat', 0.2, 0.035), ('broad', 0.36, 0.018)]:
    run(name, 1, width, reg, warm='rank1')
    mix('ranking', name)
    mix('smoothed', name)
check('mean_warm', 0.5 * store['flat'] + 0.5 * store['broad'])
mix('mean_warm', 'ranking')
if '--tree' in flags:
    from nonlinear import train
    trees = train(X, names, coefs['rank1'], cv, a, eligible, y, g, outside, report)
    for k, v in trees.items():
        check(k, v)
        for j in ('ranking', 'smoothed', 'mean_warm', 'joint', 'R4'):
            mix(j, k)
if '--extra' in flags:
    for name, n, reg, seed in [('wide_rank', 2, 0.003, 923), ('small_rank', 1, 0.0009, 17), ('medium_rank', 1, 0.007, 951)]:
        run(name, n, -1.0, reg, seed)
        for j in ('s_hard', 'smoothed', 'mean_warm', 'ranking'):
            mix(j, name)
    check('r6', np.mean([store[k] for k in ('rank1', 'rank2', 'rank3', 'wide_rank', 'small_rank', 'medium_rank')], 0))
    for k in ('R4', 's_hard', 's_mild', 's_base', 's_tight', 's_wide', 'smoothed', 'mean_warm'):
        if k in store:
            mix('r6', k)
    options = ['R4', 'ranking', 's_hard', 'mean_warm', 'r6', 'smoothed']
    if '--tree' in flags:
        options += list(trees)
    import itertools
    for i, j, k in itertools.combinations(options, 3):
        check(i + '/' + j + '/' + k, (store[i] + store[j] + store[k]) / 3, False)
    if '--tree' in flags:
        for i in range(11):
            for j in range(11 - i):
                if i + j == 0 or i == 10 or j == 10:
                    continue
                check(f'linear{i}_pair{j}_nonlinear{10 - i - j}', (i * store['mean_warm'] + j * store['r6'] + (10 - i - j) * store['tree38']) / 10.0, False)
report('chosen', chosen, current, len(scores))
if '--freeze' in flags:
    from choose import score
    raw = best * std + offset
    if chosen == 'R4':
        raw = prev.copy()
    raw[ext] = prev[ext]
    assert abs(score(y, g, raw[dev], True)[0] - current) < 1e-11
    orig = '../../r4/jigsaw/pred.csv'
    files.append(orig)
    p = np.loadtxt(orig, delimiter=',', skiprows=1)
    assert np.array_equal(ids[test], p[:, 0])
    out = expit(raw[test])
    out[ext[test]] = p[ext[test], 1]
    if chosen == 'R4':
        out = p[:, 1]
    assert np.isfinite(out).all() and len(out) == 97320
    np.save('candidate.npy', raw)
    with open('pred.csv', 'x') as f:
        f.write('id,prediction\n')
        for k, v in zip(ids[test], out):
            f.write(f'{k},{v!s}\n')
    Path('selection.json').write_text(json.dumps(dict(chosen=chosen, dev=current, r4=scores['R4'], N=len(scores), scores=scores, inputs=files, features=names, coefficients=coefs), indent=2))
    src = Path(__file__).resolve().parent
    files.extend(['pred.csv', 'candidate.npy', 'selection.json'])
    files += [str(p) for p in sorted(src.glob('*')) if p.suffix in ('.py', '.cpp', '.csv')]
    with open('frozen.txt', 'x') as f:
        for k in dict.fromkeys(files):
            with open(k, 'rb') as inp:
                print(hashlib.file_digest(inp, 'sha256').hexdigest(), ' ' + k, file=f)
    report('frozen', hashlib.sha256(Path('frozen.txt').read_bytes()).hexdigest())
