import numpy as np
import csv
from math import comb

def simulate_cover_sizes(n_users: int, n_leaves: int, r_revoked: int,
                         n_samples: int, rng: np.random.Generator) -> np.ndarray:
    
    depth = int(np.log2(n_leaves))
    assert 2 ** depth == n_leaves, "n_leaves должно быть степенью двойки"

    empty_leaves = np.arange(n_users, n_leaves)

    batch_size = 10_000
    results = np.empty(n_samples, dtype=np.int64)

    for start in range(0, n_samples, batch_size):
        bs = min(batch_size, n_samples - start)

        revoked = np.zeros((bs, n_leaves), dtype=np.uint8)

        keys = rng.random((bs, n_users))
        if r_revoked > 0:
            idx = np.argpartition(keys, r_revoked - 1, axis=1)[:, :r_revoked]
            rows = np.repeat(np.arange(bs), r_revoked)
            revoked[rows, idx.ravel()] = 1
        revoked[:, empty_leaves] = 1

        level = revoked.astype(np.int64)
        cover = np.zeros(bs, dtype=np.int64)

        for _ in range(depth):
            left = level[:, 0::2]
            right = level[:, 1::2]
            parent_steiner = (left > 0) | (right > 0)
            parent_s_int = parent_steiner.astype(np.int64)
            left_covers = (left == 0) & parent_steiner
            right_covers = (right == 0) & parent_steiner
            cover += left_covers.sum(axis=1) + right_covers.sum(axis=1)

            level = parent_s_int

        cover += (level[:, 0] == 0).astype(np.int64)

        results[start:start + bs] = cover

    return results


def theoretical_mean_cover(n_users: int, n_leaves: int, r_revoked: int) -> float:
    depth = int(np.log2(n_leaves))
    assert 2 ** depth == n_leaves

    a_leaves = np.array([1 if i < n_users else 0 for i in range(n_leaves)],
                        dtype=np.int64)

    levels: list[np.ndarray] = [None] * (depth + 1)
    levels[depth] = a_leaves
    for d in range(depth - 1, -1, -1):
        child = levels[d + 1]
        levels[d] = child[0::2] + child[1::2]


    total_C = comb(n_users, r_revoked)
    if total_C == 0:
        return 0.0

    def p_not_steiner(level_d: int) -> np.ndarray:
        a = levels[level_d]
        L = 2 ** (depth - level_d)
        out = np.zeros(len(a), dtype=np.float64)
        full = (a == L)
        if not full.any():
            return out
        a_full = a[full]
        vals = np.array([comb(n_users - int(av), r_revoked) for av in a_full],
                        dtype=object)
        probs = np.array([float(v) / float(total_C) for v in vals],
                         dtype=np.float64)
        out[full] = probs
        return out

    expected = 0.0
    root_pns = p_not_steiner(0)[0]
    expected += root_pns

    for d in range(1, depth + 1):
        pns_d = p_not_steiner(d)
        pns_parent = p_not_steiner(d - 1)
        expected += pns_d.sum() - 2.0 * pns_parent.sum()

    return expected


def main():
    n_users = 1000
    n_leaves = 1024
    n_samples = 1_000_000
    fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    rng = np.random.default_rng(seed=42)

    print(f"{'r/n':>5} {'r':>5} {'emp_mean':>12} {'emp_sd':>10} "
          f"{'theory':>12} {'|emp-th|':>10}")
    print("-" * 64)

    rows = []
    for frac in fractions:
        r = int(round(frac * n_users))
        samples = simulate_cover_sizes(n_users, n_leaves, r, n_samples, rng)
        emp_mean = float(samples.mean())
        emp_sd = float(samples.std(ddof=1))
        emp_se = emp_sd / np.sqrt(n_samples)
        theory = theoretical_mean_cover(n_users, n_leaves, r)
        print(f"{frac:>5.1f} {r:>5d} {emp_mean:>12.4f} {emp_sd:>10.4f} "
              f"{theory:>12.4f} {abs(emp_mean - theory):>10.4f}")
        rows.append({
            "frac": frac, "r": r,
            "emp_mean": emp_mean, "emp_sd": emp_sd, "emp_se": emp_se,
            "theory": theory,
        })


    with open("/Users/davidmuradan/Desktop/cryptoregata/nnl-cs-coverage/results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


if __name__ == "__main__":
    main()
