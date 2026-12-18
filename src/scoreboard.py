"""Recover the measurements embedded in the original round 5 report.

The module uses only the standard library. Sorting scores across metrics or
taking the best test result across rounds would answer a different question.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zlib

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
REPORT = ASSETS / 'Kaggle_rodada_5.png'
REPORT_HASH = '38a0b01adf57b9d783f75ba685bc3b2779f8016c2c9771034223b53fe196fb77'


def read_report():
    """Validate the frozen report, including its six embedded CSV files."""
    image = REPORT.read_bytes()
    if sha256(image).hexdigest() != REPORT_HASH:
        raise ValueError('Unexpected round 5 PNG. Download the original, not a preview.')
    fields = {}
    pos = 8
    while pos < len(image):
        size, kind = struct.unpack_from('>I4s', image, pos)
        if kind == b'iTXt':
            key, body = image[pos+8:pos+8+size].split(b'\0', 1)
            if body[:4] != b'\x01\0\0\0':
                raise ValueError('Invalid compressed UTF-8 field')
            fields[key.decode()] = zlib.decompress(body[4:])
        pos += 12 + size
    for name, ref in json.loads(fields['Index']).items():
        content = b''.join(fields[k] for k in ref['keys'])
        if sha256(content).hexdigest() != ref['sha256']:
            raise ValueError(f'Corrupt CSV in report: {name}')
    return json.loads(fields['Kaggle'], parse_float=Decimal)


def result(score, winner, direction):
    if direction not in ('min', 'max') or not score.is_finite() or winner <= 0:
        raise ValueError('Invalid score, winner or direction')
    delta = score - winner if direction == 'max' else winner - score
    outcome = 'melhor' if delta > 0 else 'pior' if delta < 0 else 'empate'
    return outcome, (100 * delta / winner if delta else Decimal(0))


def render(rows):
    f = io.StringIO()
    out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return f.getvalue().encode()


def tables(doc):
    """Only actual attempts enter attempts.csv. Carried results enter totals."""
    summary, attempts, totals = [], [], []
    latest = {}
    for r in range(1, doc['round'] + 1):
        count = 0
        for row in doc['comparison']:
            slug = row['slug']
            ref = doc['official_scores'][slug]
            winner = Decimal(ref['PrivateScoreFullPrecision'])
            if winner != row['winner_score']:
                raise ValueError(f'Reference mismatch: {slug}')
            direction = 'max' if row['higher_is_better'] else 'min'
            current = row[f'r{r}']
            if current is not None:
                outcome, gap = result(current, winner, direction)
                attempts.append(dict(round=r, slug=slug, metric=row['metric'], direction=direction,
                                     score=current, champion=winner, advantage_pct=format(gap, '.9f'),
                                     result=outcome))
                latest[slug] = (r, current, outcome, gap)
                count += 1
            if r == doc['round']:
                last, value, outcome, gap = latest[slug]
                if value != row['final']:
                    raise ValueError(f'Reported score is not the last attempt: {slug}')
                summary.append(dict(slug=slug, competition=row['competition'], metric=row['metric'],
                                    direction=direction, winner=ref['TeamName'], submission=ref['SubmissionId'],
                                    champion=winner, score=value, last_round=last,
                                    advantage_pct=format(gap, '.9f'), result=outcome, url=row['link']))
        counts = Counter(item[2] for item in latest.values())
        totals.append(dict(round=r, attempts=count, carried=len(latest)-count,
                           better=counts['melhor'], tied=counts['empate'], worse=counts['pior']))
    return {'scoreboard.csv': summary, 'attempts.csv': attempts, 'rounds.csv': totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Rebuild the three aggregate CSVs')
    args = parser.parse_args()
    data = tables(read_report())
    for name, rows in data.items():
        path = ASSETS / name
        content = render(rows)
        if args.write:
            path.write_bytes(content)
        elif not path.exists() or path.read_bytes() != content:
            raise SystemExit(f'Mismatch: {name}')
    for row in data['rounds.csv']:
        ties = 'empate' if row['tied'] == 1 else 'empates'
        print(('R{round} | {attempts} tentativas | {better} melhores, {tied} ' + ties + ', {worse} piores').format(**row))


if __name__ == '__main__':
    main()
