"""Verify R5 vehicle routes. Recompute both objective functions with local inputs."""

import argparse
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "routes"
N_CITIES, N_GIFTS = 197769, 100000
FINAL = {"prime": "last", "sleigh": "final"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archived(file):
    with gzip.open(ASSETS / file, "rb") as stream:
        return stream.read()


def metadata(kind):
    with (ASSETS / f"{kind}_runs.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    meta = {row["stage"]: row for row in rows}
    require(len(meta) == len(rows) == (44 if kind == "prime" else 20), kind)
    best = min(rows, key=lambda row: Decimal(row["score"]))
    require(best["stage"] == FINAL[kind], "Inconsistent winner")
    return meta


def validate(path, n, start):
    require(len(path) == n, f"Expected {n} items")
    seen = bytearray(n)
    for i in path:
        if not start <= i < start + n or seen[i-start]:
            raise ValueError(f"Invalid or repeated ID {i}")
        seen[i-start] = 1


def encode_prime(seq):
    return ("Path\n" + "".join(f"{x}\n" for x in seq)).encode()


def encode_sleigh(trips):
    return ("GiftId,TripId\n" + "".join(
        f"{gift},{trip}\n" for trip, items in enumerate(trips, 1) for gift in items
    )).encode()


def restore(kind, stages):
    """Decode checkpoints as changed successors relative to the final route."""
    if kind == "prime":
        raw = archived("prime.csv.gz")
        seq = list(map(int, raw.splitlines()[1:]))
        require(seq[0] == seq[-1] == 0, "Tour must begin and end in city 0")
        validate(seq[:-1], N_CITIES, 0)
        base = [0] * N_CITIES
        for i, j in zip(seq, seq[1:]):
            base[i] = j
        snapshots = json.loads(archived("prime_edges.json.gz"))
    else:
        raw = archived("sleigh.csv.gz")
        trips = []
        for row in raw.splitlines()[1:]:
            gift, trip = map(int, row.split(b","))
            if trip == len(trips) + 1:
                trips.append([])
            require(trip == len(trips), "Nonconsecutive trip IDs")
            trips[-1].append(gift)
        validate([g for trip in trips for g in trip], N_GIFTS, 1)
        base = [0] * (N_GIFTS + 1)
        for trip in trips:
            for i, j in zip(trip, trip[1:]):
                base[i] = j
        snapshots = json.loads(archived("sleigh_trips.json.gz"))

    for stage in stages:
        data = snapshots[stage]
        nxt = base.copy()
        for i, j in (data if kind == "prime" else data["delta"]).items():
            nxt[int(i)] = j
        if kind == "prime":
            seq = [0]
            for _ in range(N_CITIES):
                seq.append(nxt[seq[-1]])
            validate(seq[:-1], N_CITIES, 0)
            require(seq[-1] == 0, f"Open tour {stage}")
            yield stage, seq
        else:
            seen = bytearray(N_GIFTS + 1)
            trips = []
            for start in data["starts"]:
                trip = []
                i = start
                while i:
                    if not 1 <= i <= N_GIFTS or seen[i]:
                        raise ValueError(f"Duplicate or invalid gift {i}")
                    seen[i] = 1
                    trip.append(i)
                    i = nxt[i]
                require(trip, "Empty route")
                trips.append(trip)
            require(sum(seen) == N_GIFTS, f"Missing gifts {stage}")
            yield stage, trips


def city_data(source):
    with source.open(encoding="utf-8-sig") as stream:
        points = {int(row["CityId"]): (float(row["X"]), float(row["Y"]))
                  for row in csv.DictReader(stream)}
    validate(list(points), N_CITIES, 0)
    prime = bytearray([1]) * N_CITIES
    prime[:2] = b"\0\0"
    for i in range(2, math.isqrt(N_CITIES) + 1):
        if prime[i]:
            for j in range(i*i, N_CITIES, i):
                prime[j] = 0
    return points, prime


def gift_data(source):
    points = {}
    with source.open(encoding="utf-8-sig") as stream:
        if not stream.readline().startswith("Gifts:"):
            stream.seek(0)
        for row in csv.DictReader(stream):
            lat = math.radians(float(row["Latitude"]))
            lon = math.radians(float(row["Longitude"]))
            weight = Decimal(row["Weight"])
            require(weight.is_finite() and weight > 0, "Invalid gift weight")
            xyz = math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)
            points[int(row["GiftId"])] = xyz, weight
    validate(list(points), N_GIFTS, 1)
    return points


def prime_score(seq, inputs, row):
    points, prime = inputs
    lengths = [math.dist(points[i], points[j]) for i, j in zip(seq, seq[1:])]
    # The departure ID, not the destination, controls the tenth-step surcharge.
    fees = [lengths[j] * 0.1 for j in range(9, N_CITIES, 10) if not prime[seq[j]]]
    require(len(fees) == int(row["penalized"]), "Penalty count")
    geometry, extra = math.fsum(lengths), math.fsum(fees)
    require(abs(geometry - float(row["geometry"])) < 1e-7, "Geometry")
    require(abs(extra - float(row["surcharge"])) < 1e-7, "Prime surcharge")
    return geometry + extra


def arc(u, v):
    a, b, c = u
    d, e, f = v
    cross = math.hypot(b*f-c*e, c*d-a*f, a*e-b*d)
    return 6371 * math.atan2(cross, a*d+b*e+c*f)


def trip_cost(trip, points):
    north = (0., 0., 1.)
    prev, distance, mass = north, 0., Decimal(0)
    weighted = []
    for gift in trip:
        position, weight = points[gift]
        mass += weight
        distance += arc(prev, position)
        weighted.append(distance * float(weight))
        prev = position
    require(mass <= 1000, "Overweight sleigh")
    weighted.append(10 * (distance + arc(prev, north)))
    return math.fsum(weighted), mass


def sleigh_score(trips, points, row):
    costs, masses = zip(*(trip_cost(trip, points) for trip in trips))
    require(abs(float(max(masses)) - float(row["max_load"])) < 1e-9, "Peak mass")
    return math.fsum(costs)


def check(kind, data, full):
    meta = metadata(kind)
    final = FINAL[kind]
    require(sha256(archived(f"{kind}.csv.gz")).hexdigest() == meta[final]["sha256"],
            f"Unexpected final {kind} file")
    if kind == "prime":
        encode, score, tol = encode_prime, prime_score, 1e-7
    else:
        encode, score, tol = encode_sleigh, sleigh_score, .001
    stages = list(meta) if full else [final]
    for stage, seq in restore(kind, stages):
        row = meta[stage]
        require(sha256(encode(seq)).hexdigest() == row["sha256"], f"Bad hash {kind}/{stage}")
        if kind == "prime":
            require(abs(float(row["geometry"]) + float(row["surcharge"])
                        - float(row["score"])) < tol, "Cost components disagree")
        else:
            require(len(seq) == int(row["tours"]), "Wrong number of routes")
            require(int(row["items"]) == N_GIFTS and float(row["max_load"]) <= 1000,
                    "Inconsistent trip metadata")
        if data is not None:
            observed = score(seq, data, row)
            require(abs(observed - float(row["score"])) < tol, f"Bad score {kind}/{stage}")
    status = "recalculated" if data is not None else "structure and hash only"
    print(f"{kind} | {len(stages)} checked | {status} | archived R5 {meta[final]['score']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=Path)
    parser.add_argument("--gifts", type=Path)
    parser.add_argument("--all", action="store_true", help="Include intermediate candidates")
    args = parser.parse_args()
    check("prime", city_data(args.cities) if args.cities else None, args.all)
    check("sleigh", gift_data(args.gifts) if args.gifts else None, args.all)


if __name__ == "__main__":
    main()
