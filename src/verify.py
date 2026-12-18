"""Check every module against the archived measurements. No network access."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from scoreboard import ASSETS, ROOT, read_report, render, tables

MODULES = ('m5', 'higgs', 'jigsaw', 'march', 'workshop', 'routes', 'packing')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(name):
    return json.loads((ASSETS / name).read_bytes(), parse_float=Decimal)


def route_score(task):
    with (ASSETS / 'routes' / f'{task}_runs.csv').open(encoding='utf8') as f:
        return min(Decimal(r['score']) for r in csv.DictReader(f))


def crosscheck(rows):
    local = {item['slug']: item['score'] for item in read_json('m5/results.json')['results']}
    local['higgs-boson'] = read_json('higgs/scores.json')['r2']['private_score']
    jigsaw = read_json('jigsaw/results.json')
    local[jigsaw['competition']] = jigsaw['test']['score']
    march = read_json('march/scores.json')
    for year in ('2025', '2026'):
        local['march-machine-learning-mania-' + year] = march[year]['Brier']
    local['santas-stolen-sleigh'] = route_score('sleigh')
    local['traveling-santa-2018-prime-paths'] = route_score('prime')
    local['santa-workshop-tour-2019'] = read_json('workshop/record.json')['total_float']
    local['santa-2025'] = read_json('packing/report.json')['final']
    check(len(rows) == len(local) == 10, 'Unexpected number of competitions')
    for row in rows:
        slug = row['slug']
        check(row['score'] == local[slug], f'Module disagrees with scoreboard for {slug}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Also run all five optional input files from this directory')
    args = parser.parse_args()
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        parser.error('Enable Python assertions for the module checks')
    with (ASSETS / 'SHA256SUMS').open(encoding='utf8') as f:
        manifest = {row[66:].strip(): row[:64] for row in f}
    for name, expected in manifest.items():
        check(sha256((ASSETS / name).read_bytes()).hexdigest() == expected, f'Asset changed: {name}')
    expected = tables(read_report())
    for name, rows in expected.items():
        check(render(rows) == (ASSETS / name).read_bytes(), f'{name} differs from archived results')
    crosscheck(expected['scoreboard.csv'])
    check(len(expected['attempts.csv']) == 36, 'Incomplete history')
    print(f'OK | {len(manifest)} arquivos, 36 tentativas, 10 notas conferidas.', flush=True)
    options = {}
    if args.data:
        d = args.data.resolve()
        options = {
            'higgs': ['--data', d / 'atlas-higgs-challenge-2014-v2.csv.gz'],
            'jigsaw': ['--labels', d / 'test_private_expanded.csv'],
            'workshop': ['--families', d / 'family_data.csv'],
            'routes': ['--all', '--cities', d / 'cities.csv', '--gifts', d / 'gifts.csv'],
        }
        for values in options.values():
            for arg in values:
                if isinstance(arg, Path):
                    check(arg.is_file(), f'Missing external input: {arg}')
    for module in MODULES:
        print(f'\n[{module}]', flush=True)
        subprocess.run([sys.executable, '-B', ROOT / 'src' / module / 'check.py',
                        *options.get(module, ())], cwd=ROOT, check=True)
    print('\nOK | 7 módulos conferidos.')


if __name__ == '__main__':
    main()
