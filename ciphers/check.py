"""Self-test: official test vectors, key-free end, generators, MixColumns-exchange variants.

Run from the repository root:  python -m ciphers.check
"""
import numpy as np

from . import CIPHERS, KEYFREE_END
from .common import U64, random_words
from .exchanged import MATRICES, VARIANTS, branch_number, variant


def main():
    rng = np.random.default_rng(0)
    ok = True
    for name, c in CIPHERS.items():
        tv = c.test_vectors()
        ok &= all(tv)
        print(f"{c.NAME:8s} test vectors: {sum(tv)}/{len(tv)} OK")

    # undoing the key-free end: CRAFT difference of r rounds -> r - 1 rounds; SKINNY rows 2-3 -> state of r - 1 rounds
    for name, undo in KEYFREE_END.items():
        c = CIPHERS[name]
        for nr in (3, 6, 8):
            key, p = c.random_keys(1000, rng), random_words(1000, 64, rng)
            d = U64(c.DIFFS[0])
            if name == "craft":
                a = undo(c.encrypt(p, key, nr)) ^ undo(c.encrypt(p ^ d, key, nr))
                b = c.encrypt(p, key, nr - 1) ^ c.encrypt(p ^ d, key, nr - 1)
            else:
                a = undo(c.encrypt(p, key, nr)) & U64(0xFFFFFFFF)
                b = c.encrypt(p, key, nr - 1) & U64(0xFFFFFFFF)
            ok &= bool(np.array_equal(a, b))
        print(f"{c.NAME:8s} key-free end undone: OK")

    for name, c in CIPHERS.items():
        x, y = c.make_train_data_3rd_order(1000, 2, rng=rng)
        ok &= x.shape == (1000, 8 * c.BLOCK_BITS) and set(np.unique(y)) <= {0, 1}

    print("branch numbers:", {k: branch_number(m) for k, m in MATRICES.items()})
    for host, donor in VARIANTS:
        v = variant(host, donor)
        key, p = v.random_keys(1000, rng), random_words(1000, 64, rng)
        differs = np.mean(v.encrypt(p, key, 2) != CIPHERS[host].encrypt(p, key, 2))
        print(f"  {v.NAME:24s} differs from {CIPHERS[host].NAME} on {differs:.0%} of inputs")
        ok &= differs > 0.9
    print("ALL OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    main()
