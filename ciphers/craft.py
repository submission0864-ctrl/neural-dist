"""CRAFT (ToSC 2019). Reduced-round outputs are taken after the S-box layer."""
import numpy as np

from .common import U64, cube_ciphertexts, get_cells, make_train_data, mix_cells, random_words, set_cells

NAME = "CRAFT"
BLOCK_BITS = 64
NR_FULL = 32

SBOX = np.array([0xC, 0xA, 0xD, 0x3, 0xE, 0xB, 0xF, 0x7, 0x8, 0x9, 0x1, 0x5, 0x0, 0x2, 0x4, 0x6], dtype=U64)
PN = [0xF, 0xC, 0xD, 0xE, 0xA, 0x9, 0x8, 0xB, 0x6, 0x5, 0x4, 0x7, 0x1, 0x2, 0x3, 0x0]   # PermuteNibbles (involution)
Q = [0xC, 0xA, 0xF, 0x5, 0xE, 0x8, 0x9, 0x2, 0xB, 0x3, 0x7, 0x4, 0x6, 0x0, 0x1, 0xD]    # tweak permutation
MC = [[1, 0, 1, 1], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]                           # MixColumn (involution)
COLUMNS = [(c, c + 4, c + 8, c + 12) for c in range(4)]
RC3 = ([1, 4, 2, 5, 6, 7, 3] * 5)[:NR_FULL]
RC4 = ([1, 8, 4, 2, 9, 0xC, 6, 0xB, 5, 0xA, 0xD, 0xE, 0xF, 7, 3] * 3)[:NR_FULL]

DIFFS = (0x0000A00000000000, 0x0000000A00000000, 0x000000A000000000)   # input differences d1, d2, d3


def _tweakeys(k0, k1, t):
    """TK0 = K0^T, TK1 = K1^T, TK2 = K0^Q(T), TK3 = K1^Q(T), as cell lists."""
    K0, K1, T = get_cells(k0), get_cells(k1), get_cells(t)
    QT = [T[Q[i]] for i in range(16)]
    return [[a ^ b for a, b in zip(K, TT)] for K, TT in ((K0, T), (K1, T), (K0, QT), (K1, QT))]


def random_keys(n, rng):
    """128-bit key K0 || K1 and a random tweak T per sample."""
    return random_words(n, 64, rng), random_words(n, 64, rng), random_words(n, 64, rng)


def encrypt(p, key, nr):
    """Round: MixColumn, AddConstant, AddTweakey, PermuteNibbles, SubBox (last full round: no PN, SB)."""
    tk = _tweakeys(*key)
    s = get_cells(np.asarray(p, dtype=U64))
    for r in range(nr):
        s = mix_cells(s, MC, COLUMNS)
        s[4] = s[4] ^ U64(RC4[r])
        s[5] = s[5] ^ U64(RC3[r])
        s = [s[i] ^ tk[r % 4][i] for i in range(16)]
        if r != NR_FULL - 1:
            s = [SBOX[s[PN[i]]] for i in range(16)]
    return set_cells(s)


def undo_keyfree_end(c):
    """Undo SubBox, PermuteNibbles and MixColumn of the last round; the difference becomes that of r - 1 rounds."""
    t = [SBOX[x] for x in get_cells(c)]             # the S-box is an involution
    u = [t[PN[i]] for i in range(16)]               # PN is an involution
    return set_cells(mix_cells(u, MC, COLUMNS))     # MC is an involution


def make_train_data_1st_order(n, nr, diff=DIFFS[0], rng=None):
    return make_train_data(n, nr, [diff], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_2nd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], rng=None):
    return make_train_data(n, nr, [d1, d2], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_3rd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], d3=DIFFS[2], rng=None):
    return make_train_data(n, nr, [d1, d2, d3], encrypt, random_keys, BLOCK_BITS, rng)


def ciphertexts(n, nr, order, rng=None, peel=None):
    return cube_ciphertexts(n, nr, DIFFS[:order], encrypt, random_keys, BLOCK_BITS, rng, peel)


def test_vectors():
    """The four test vectors of the specification (K0, K1, T, P, C)."""
    tv = [(0x0, 0x0, 0x0, 0x0, 0xF630538883063100),
          (0x0, 0x0, 0x0123456789ABCDEF, 0x0123456789ABCDEF, 0x2DB468477C1D6C59),
          (0x0123456789ABCDEF, 0xFEDCBA9876543210, 0x0, 0xFEDCBA9876543210, 0x9EDA9131B9155B51),
          (0x27A6781A43F364BC, 0x916708D5FBB5AEFE, 0x54CD94FFD0670A58, 0x5734F006D8D88A3E, 0xA17D6BD4BEEB996F)]
    a = lambda v: np.array([v], dtype=U64)
    return [int(encrypt(a(p), (a(k0), a(k1), a(t)), 32)[0]) == c for k0, k1, t, p, c in tv]
