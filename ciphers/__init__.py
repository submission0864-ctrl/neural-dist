"""The eight SPN ciphers of the paper, with a common interface.

Every module has: NAME, BLOCK_BITS, DIFFS (d1, d2, d3), random_keys(n, rng), encrypt(p, key, nr),
make_train_data_{1st,2nd,3rd}_order(n, nr, ...) and ciphertexts(n, nr, order).
"""
from . import beanie, craft, gift, led, mantis, midori, present, skinny

CIPHERS = {
    "beanie": beanie,
    "led": led,
    "mantis": mantis,
    "midori": midori,
    "skinny": skinny,
    "craft": craft,
    "present": present,
    "gift": gift,
}

# ciphers whose reduced-round output ends with operations that use no key
KEYFREE_END = {"skinny": skinny.undo_keyfree_end, "craft": craft.undo_keyfree_end}
