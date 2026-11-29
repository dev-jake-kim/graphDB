"""Accuracy per condition and paired tests (exact McNemar + bootstrap 95% CI of the difference).

Usage: python scripts/analyze_connectivity.py results/judged_conn_answers.csv [--out results/conn_summary.csv]
"""

import argparse
import csv
import math
import random
from collections import defaultdict

PAIRS = [('connect', 'nonconnect'), ('connect', 'fixed_only'), ('nonconnect', 'fixed_only'),
         ('relevance', 'fixed_only'), ('connect', 'relevance')]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def boot_ci(diffs: list[int], reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    rnd = random.Random(seed)
    n = len(diffs)
    stats = sorted(sum(diffs[rnd.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return stats[int(0.025 * reps)], stats[int(0.975 * reps)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('judged')
    p.add_argument('--out', default=None)
    args = p.parse_args()
    rows = list(csv.DictReader(open(args.judged, newline='')))
    by = defaultdict(dict)  # qid -> cond -> row
    for r in rows:
        by[r['question_id']][r['condition']] = r
    conds = sorted({r['condition'] for r in rows})
    qtypes = sorted({r['question_type'] for r in rows})
    out = []

    def subset(name, qids):
        for c in conds:
            acc = [int(by[q][c]['correct']) for q in qids if c in by[q]]
            out.append({'subset': name, 'comparison': c, 'n': len(acc),
                        'accuracy_or_diff': round(100 * sum(acc) / len(acc), 2) if acc else None})
        for a, b in PAIRS:
            qs = [q for q in qids if a in by[q] and b in by[q]]
            if not qs:
                continue
            x = [int(by[q][a]['correct']) for q in qs]
            y = [int(by[q][b]['correct']) for q in qs]
            only_a = sum(1 for i, j in zip(x, y) if i and not j)
            only_b = sum(1 for i, j in zip(x, y) if j and not i)
            lo, hi = boot_ci([i - j for i, j in zip(x, y)])
            out.append({'subset': name, 'comparison': f'{a} - {b}', 'n': len(qs),
                        'accuracy_or_diff': round(100 * (sum(x) - sum(y)) / len(qs), 2),
                        'ci95': f'[{100 * lo:.2f}, {100 * hi:.2f}]',
                        'only_first_correct': only_a, 'only_second_correct': only_b,
                        'mcnemar_p': round(mcnemar_exact(only_a, only_b), 4)})

    allq = sorted(by)
    subset('all', allq)
    for t in qtypes:
        subset(t, [q for q in allq if next(iter(by[q].values()))['question_type'] == t])
    # MuSiQue: pool sub-types (3hop1, 3hop2, ...) by hop count (2hop, 3hop, 4hop)
    for hop in sorted({t[:4] for t in qtypes if t[:1].isdigit() and t[1:4] == 'hop'} - set(qtypes)):
        subset(hop, [q for q in allq if q.startswith(hop)])
    subset('abstention', [q for q in allq if next(iter(by[q].values()))['is_abstention'] == 'True'])
    # questions where the connect condition actually merged seed components the most
    merged = sorted(allq, key=lambda q: int(by[q]['fixed_only']['seed_components'])
                    - int(by[q]['connect']['seed_components']), reverse=True)
    subset('top-half seed-component reduction', merged[:len(merged) // 2])

    cols = ['subset', 'comparison', 'n', 'accuracy_or_diff', 'ci95', 'only_first_correct',
            'only_second_correct', 'mcnemar_p']
    for r in out:
        print('  '.join(f'{c}={r.get(c, "")}' for c in cols if r.get(c, '') != ''))
    if args.out:
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(out)


if __name__ == '__main__':
    main()
