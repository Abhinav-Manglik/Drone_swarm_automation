"""Task allocation: which follower inspects which target.

Pure functions, no I/O (unit-tested in tests/test_offline.py).

Problem: F idle followers, T waiting targets, cost[f][t] = flight distance (metres),
or ``math.inf`` when follower f may not take target t (safety check failed).
Wanted: as many targets assigned as possible, and among those the smallest total
distance. This is the classic *assignment problem* (solved exactly by the Hungarian
algorithm). With the handful of drones in this project, trying every pairing is
instant and exact, so that is what ``assign`` does; for large teams it falls back to
a greedy cheapest-pair-first heuristic.

Why not "nearest follower first"? Example: followers A, B and targets 1, 2 with
    cost = [[10, 20],     # A->1, A->2
            [11, 100]]    # B->1, B->2
Greedy by target 1 first gives A->1, B->2 = 110 m; the optimum is A->2, B->1 = 31 m.
"""

from __future__ import annotations

import itertools
import math
from typing import List, Sequence, Tuple

Pair = Tuple[int, int]  # (follower_index_in_matrix, target_index_in_matrix)

EXACT_MAX = 8  # exact search up to 8 x 8 (8! = 40320 permutations)


def total_cost(cost: Sequence[Sequence[float]], pairs: Sequence[Pair]) -> float:
    return sum(cost[f][t] for f, t in pairs)


def assign_greedy(cost: Sequence[Sequence[float]]) -> List[Pair]:
    """Repeatedly take the cheapest allowed (follower, target) pair."""
    cells = sorted((c, f, t) for f, row in enumerate(cost) for t, c in enumerate(row) if math.isfinite(c))
    used_f, used_t, out = set(), set(), []
    for _, f, t in cells:
        if f not in used_f and t not in used_t:
            used_f.add(f)
            used_t.add(t)
            out.append((f, t))
    return sorted(out)


def assign(cost: Sequence[Sequence[float]]) -> List[Pair]:
    """Optimal assignment: max number of pairs, then min total cost.

    ``cost`` has one row per follower and one column per target; ``inf`` = not allowed.
    Returns (row, column) pairs sorted by row.
    """
    n_f = len(cost)
    n_t = len(cost[0]) if n_f else 0
    if n_f == 0 or n_t == 0:
        return []
    if max(n_f, n_t) > EXACT_MAX:
        return assign_greedy(cost)
    best: List[Pair] = []
    best_key = (0, 0.0)
    # Pad the smaller side with "nobody" (None) so every permutation is a full matching.
    size = max(n_f, n_t)
    cols = list(range(n_t)) + [None] * (size - n_t)
    rows = list(range(n_f)) + [None] * (size - n_f)
    seen = set()
    for perm in itertools.permutations(cols):
        pairs = [(f, t) for f, t in zip(rows, perm)
                 if f is not None and t is not None and math.isfinite(cost[f][t])]
        key_pairs = tuple(pairs)
        if key_pairs in seen:
            continue
        seen.add(key_pairs)
        key = (-len(pairs), total_cost(cost, pairs))
        if not best and pairs or (pairs and key < best_key):
            best, best_key = pairs, key
    return sorted(best)
