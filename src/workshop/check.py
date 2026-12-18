"""Evaluate a Santa's Workshop assignment with 70 decimal digits."""
import argparse
import csv
import hashlib
import json
from decimal import Decimal as D, localcontext
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / 'assets' / 'workshop'


def read_data(path):
    with path.open(encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))[1:]
    data = {int(r[0]): list(map(int, r[1:])) for r in rows}
    if len(rows) != 5000 or set(data) != set(range(5000)) or any(len(r) != 11 for r in data.values()):
        raise ValueError('Expected family_data.csv with 5000 families, 10 choices and size')
    return data


def read_solution(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    days = {int(r['family_id']): int(r['assigned_day']) for r in rows}
    if len(rows) != 5000 or set(days) != set(range(5000)) or not all(1 <= v <= 100 for v in days.values()):
        raise ValueError('Invalid assignment')
    return days


def cost(record, day):
    choices = record[:-1]
    k = choices.index(day) if day in choices else 10
    fixed = (0, 50, 50, 100, 200, 200, 300, 300, 400, 500, 500)
    variable = (0, 0, 9, 9, 9, 18, 18, 36, 36, 235, 434)
    return fixed[k] + variable[k] * record[-1], k


def total(daily):
    occ = [r[1] for r in daily]
    if len(occ) != 100 or min(occ) < 125 or max(occ) > 300 or sum(occ) != 21003:
        raise ValueError("Infeasible attendance")
    with localcontext() as ctx:
        ctx.prec = 70
        occ.append(occ[-1])
        acc = sum(D(occ[t] - 125) / 400 * D(occ[t]) ** (D('0.5') + D(abs(occ[t]-occ[t+1]))/50)
                  for t in reversed(range(100)))
        return sum(r[2] for r in daily) + acc


def evaluate(data, days):
    daily = [[i + 1, 0, 0] for i in range(100)]
    by_rank = [0] * 11
    for i, d in days.items():
        fee, k = cost(data[i], d)
        daily[d-1][1] += data[i][-1]
        daily[d-1][2] += fee
        by_rank[k] += 1
    return total(daily), daily, by_rank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--families', type=Path, help='Optional family_data.csv')
    args = p.parse_args()
    ref = json.loads((ASSETS / 'record.json').read_text())
    answer = ASSETS / 'selected.csv'
    assert hashlib.sha256(answer.read_bytes()).hexdigest() == ref['sha256']
    days = read_solution(answer)
    with (ASSETS / 'daily.csv').open() as f:
        daily = [list(map(int, r)) for r in list(csv.reader(f))[1:]]
    assert [r[0] for r in daily] == list(range(1, 101))
    assert sum(r[2] for r in daily) == ref['preference']
    value = total(daily)
    assert str(value) == ref['total'] and float(value) == float(ref['champion']['PrivateScoreFullPrecision'])
    replay = read_solution(ASSETS / 'replay.csv')
    assert sum(days[i] != replay[i] for i in days) == 6
    with (ASSETS / 'trajectory.csv').open() as f:
        trajectory = list(csv.DictReader(f))
    for row, name in [(trajectory[0], 'round1.csv'), (trajectory[-2], 'seed.csv'),
                      (trajectory[-1], 'selected.csv')]:
        assert row['sha256'] == hashlib.sha256((ASSETS / name).read_bytes()).hexdigest()
    if args.families:
        data = read_data(args.families)
        assert evaluate(data, days) == evaluate(data, replay) == (value, daily, ref['counts'])
        for i, name in [(0, 'round1.csv'), (-2, 'seed.csv')]:
            assert float(evaluate(data, read_solution(ASSETS / name))[0]) == float(trajectory[i]['total'])
    print('Workshop:', float(value), 'from', 'family records' if args.families else 'daily totals')


if __name__ == '__main__':
    main()
