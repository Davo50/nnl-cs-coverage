import sys
sys.path.insert(0, "/Users/davidmuradan/Desktop/cryptoregata/nnl-cs-coverage")
from itertools import combinations
import numpy as np
from nnl_cs import simulate_cover_sizes, theoretical_mean_cover


def brute_force_cover_size(revoked_set, n_leaves):
    depth = int(np.log2(n_leaves))
    assert 2 ** depth == n_leaves
    revoked = np.zeros(n_leaves, dtype=np.int64)
    for i in revoked_set:
        revoked[i] = 1
    level = revoked.copy()
    cover = 0
    for _ in range(depth):
        left = level[0::2]
        right = level[1::2]
        parent = ((left > 0) | (right > 0)).astype(np.int64)
        cover += int(((left == 0) & (parent == 1)).sum())
        cover += int(((right == 0) & (parent == 1)).sum())
        level = parent
    if level[0] == 0:
        cover += 1
    return cover


def brute_force_expected(n_users, n_leaves, r):
    empty = set(range(n_users, n_leaves))
    total = 0
    count = 0
    for combo in combinations(range(n_users), r):
        revoked = set(combo) | empty
        total += brute_force_cover_size(revoked, n_leaves)
        count += 1
    return total / count


def test():
    n_users = 8
    n_leaves = 8
    rng = np.random.default_rng(0)
    for r in range(0, n_users + 1):
        bf = brute_force_expected(n_users, n_leaves, r)
        th = theoretical_mean_cover(n_users, n_leaves, r)
        sim = simulate_cover_sizes(n_users, n_leaves, r, 50_000, rng).mean()
        print(f"r={r}: brute={bf:.6f}  theory={th:.6f}  sim={sim:.6f}  "
              f"|bf-th|={abs(bf-th):.2e}  |sim-bf|={abs(sim-bf):.3f}")


if __name__ == "__main__":
    test()
