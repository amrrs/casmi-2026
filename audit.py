"""Paired MRR@25 diagnostics on canonical connectivity IDs. Python 3.10+."""
import argparse
import csv
import math
import random
from collections import defaultdict
from statistics import mean


def rr(truth, guesses):
    if len(guesses) > 25:
        raise ValueError("Too many guesses")
    return 1 / (guesses.index(truth) + 1) if truth in guesses else 0.


def read(path):
    """One row per identity in one availability experiment per file."""
    rows, identities, groups = [], set(), {}
    fields = "identity scaffold source instrument availability fold truth baseline challenger".split()
    with open(path, newline="", encoding="utf8") as handle:
        for line, r in enumerate(csv.DictReader(handle), 2):
            if any(not r.get(k, "").strip() for k in fields[:-2]) or any(
                    r.get(k) is None for k in fields[-2:]):
                raise ValueError(f"Missing required field on line {line}")
            mid, scaffold = r["identity"], r["scaffold"]
            if mid in identities:
                raise ValueError(f"Repeated identity {mid}")
            identities.add(mid)
            if groups.setdefault(scaffold, r["fold"]) != r["fold"]:
                raise ValueError(f"Scaffold {scaffold} crosses folds")
            a, b = (r[k].split() for k in fields[-2:])
            # Empty predictions keep failed queries in the denominator.
            x, y = rr(r["truth"], a), rr(r["truth"], b)
            rows.append(dict(r, x=x, y=y, d=y-x, same=bool(a and b and a[0] == b[0])))
    if not rows:
        raise ValueError("Empty evaluation")
    return rows


def cluster_interval(rows, draws=12000, seed=461):
    groups = defaultdict(list)
    for r in rows:
        groups[r["scaffold"]].append(r["d"])
    if len(groups) < 2:
        return None
    stats = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(seed)
    sampled = []
    for _ in range(draws):
        total = n = 0
        for s, size in rng.choices(stats, k=len(stats)):
            total += s
            n += size
        sampled.append(total/n)
    sampled.sort()

    def quantile(p):
        f = (draws - 1) * p
        i = math.floor(f)
        return sampled[i] + (sampled[math.ceil(f)] - sampled[i]) * (f-i)

    return quantile(.025), quantile(.975)


def summary(rows):
    d = sorted(r["d"] for r in rows)
    return {
        "n": len(rows),
        "MRR A": mean(r["x"] for r in rows), "MRR B": mean(r["y"] for r in rows),
        "delta": mean(d), "better": sum(t > 0 for t in d), "worse": sum(t < 0 for t in d),
        "top1 gained": sum(r["x"] < 1 == r["y"] for r in rows),
        "top1 lost": sum(r["y"] < 1 == r["x"] for r in rows),
        "recovered": sum(r["x"] == 0 < r["y"] for r in rows),
        "evicted": sum(r["y"] == 0 < r["x"] for r in rows),
        "same first": sum(r["same"] for r in rows),
        "drop highest 5": mean(d[:-5]) if len(d) > 5 else None,
    }


def report(rows):
    for key, value in summary(rows).items():
        print(key, round(value, 6) if isinstance(value, float) else value)
    print("95% paired scaffold interval", cluster_interval(rows))
    for dim in ("source", "instrument", "availability", "fold"):
        for label in sorted({r[dim] for r in rows}):
            subset = [r["d"] for r in rows if r[dim] == label]
            print(dim, label, "n", len(subset), "delta", round(mean(subset), 6))
            if dim == "source" and len(subset) < len(rows):
                print("  excluding", label, round(mean(r["d"] for r in rows if r[dim] != label), 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    report(read(parser.parse_args().csv))
