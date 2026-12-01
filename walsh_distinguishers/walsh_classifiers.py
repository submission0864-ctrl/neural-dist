"""Walsh-feature distinguishers: Walsh-LLR and logistic regression (paper Section 7, Algorithm 3, Tables 1, 9, 15).

Features of a sample: the bits z_b = (-1)^(Delta C_b) of the order-k difference Delta C (XOR of the 2^k
ciphertexts), its normalized Hamming weight, and the products z_i z_j of the 100 pairs with the largest
|p(e_i + e_j) - q(e_i + e_j)| on the calibration set. For SKINNY and CRAFT the key-free end of the cipher
is undone first (as in the paper; --no-peel to switch it off).

Examples (from the repository root):
  python walsh_distinguishers/walsh_classifiers.py --cipher led --order 3                    # Table 9 row
  python walsh_distinguishers/walsh_classifiers.py --cipher gift --order 1 --rounds 6 7 --n-eval 1000000   # Table 1
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ciphers import CIPHERS, KEYFREE_END  # noqa: E402

TABLE9_ROUNDS = {"beanie": [1, 2, 3, 4], "present": [4, 5, 6, 7], "led": [2, 3, 4, 5], "midori": [4, 5, 6, 7],
                 "skinny": [5, 6, 7, 8], "gift": [4, 5, 6, 7], "mantis": [1, 2, 3, 4], "craft": [6, 7, 8, 9]}


def difference_bits(cts, bits):
    """(n, bits) 0/1 matrix of the order-k difference, MSB first."""
    y = np.bitwise_xor.reduce(np.stack(cts), axis=0)
    return np.unpackbits(y.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1)[:, 64 - bits:]


def to_pm1(b):
    return 1.0 - 2.0 * b.astype(np.float32)


class WalshLLR:
    """Lambda(z) = sum_b beta_b z_b with beta_b = p(e_b) - q(e_b); threshold = midpoint of the class means."""

    def fit(self, z, y):
        y1 = y.astype(bool)
        self.beta = z[y1].mean(axis=0) - z[~y1].mean(axis=0)
        s = z @ self.beta
        self.tau = 0.5 * (s[y1].mean() + s[~y1].mean())
        return self

    def score(self, z):
        return z @ self.beta

    def accuracy(self, z, y):
        return float(np.mean((self.score(z) > self.tau) == y.astype(bool)))


def top_pairs(z, y, k=100, chunk=100):
    """The k pairs (i, j) with the largest |p(e_i + e_j) - q(e_i + e_j)|."""
    y1 = y.astype(bool)
    pairs = list(itertools.combinations(range(z.shape[1]), 2))
    bias = np.empty(len(pairs))
    z1, z0 = z[y1], z[~y1]
    for s in range(0, len(pairs), chunk):
        i = np.array([p[0] for p in pairs[s:s + chunk]])
        j = np.array([p[1] for p in pairs[s:s + chunk]])
        bias[s:s + chunk] = (z1[:, i] * z1[:, j]).mean(axis=0) - (z0[:, i] * z0[:, j]).mean(axis=0)
    return [pairs[t] for t in np.argsort(-np.abs(bias))[:k]]


def features(b, pairs):
    """[z_b, wt / n, z_i z_j for the selected pairs]."""
    z = to_pm1(b)
    cols = [z, (b.sum(axis=1, dtype=np.float32) / b.shape[1])[:, None]]
    if pairs:
        i, j = np.array(pairs).T
        cols.append(z[:, i] * z[:, j])
    return np.concatenate(cols, axis=1)


def evaluate(name, order, nr, n_train=500_000, n_calib=200_000, n_eval=200_000, n_pairs=100, peel=True, seed=None):
    """Accuracy of both classifiers at nr rounds, and the CPU time of each phase."""
    c = CIPHERS[name]
    undo = KEYFREE_END.get(name) if peel else None
    rng = np.random.default_rng(seed)
    t = {"start": time.perf_counter()}
    data = {}
    for part, n in (("calib", n_calib), ("train", n_train), ("eval", n_eval)):
        cts, y = c.ciphertexts(n, nr, order, rng, undo)
        data[part] = (difference_bits(cts, c.BLOCK_BITS), y)
    t["gen"] = time.perf_counter()
    bc, yc = data["calib"]
    llr = WalshLLR().fit(to_pm1(bc), yc)
    pairs = top_pairs(to_pm1(bc), yc, n_pairs) if n_pairs else []
    t["cal"] = time.perf_counter()
    bt, yt = data["train"]
    lr = LogisticRegression(max_iter=200, C=1.0).fit(features(bt, pairs), yt)
    t["lr"] = time.perf_counter()
    be, ye = data["eval"]
    fe = features(be, pairs)
    t["feat"] = time.perf_counter()
    acc_llr = llr.accuracy(to_pm1(be), ye)
    acc_lr = float(lr.score(fe, ye))
    t["pred"] = time.perf_counter()
    return {"cipher": name, "order": order, "rounds": nr, "llr": acc_llr, "lr": acc_lr, "weights": fe.shape[1] + 1,
            "t_gen": t["gen"] - t["start"], "t_cal": t["cal"] - t["gen"], "t_lr": t["lr"] - t["cal"],
            "t_pred": t["pred"] - t["feat"], "t_total": t["pred"] - t["start"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", choices=list(CIPHERS), required=True)
    ap.add_argument("--order", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--rounds", type=int, nargs="+", help="default: the rounds of Table 9")
    ap.add_argument("--n-train", type=int, default=500_000)
    ap.add_argument("--n-calib", type=int, default=200_000)
    ap.add_argument("--n-eval", type=int, default=200_000)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--no-peel", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    print(f"{'cipher':8s} {'order':>5s} {'r':>3s} {'Walsh-LLR':>10s} {'LogReg':>8s} {'weights':>8s}   "
          f"time (s): gen / cal / LR / pred / total")
    for r in a.rounds or TABLE9_ROUNDS[a.cipher]:
        res = evaluate(a.cipher, a.order, r, a.n_train, a.n_calib, a.n_eval, a.pairs, not a.no_peel, a.seed)
        print(f"{CIPHERS[a.cipher].NAME:8s} {a.order:>5d} {r:>3d} {100 * res['llr']:>10.2f} {100 * res['lr']:>8.2f} "
              f"{res['weights']:>8d}   {res['t_gen']:.2f} / {res['t_cal']:.2f} / {res['t_lr']:.2f} / "
              f"{res['t_pred']:.3f} / {res['t_total']:.2f}", flush=True)


if __name__ == "__main__":
    main()
