"""MANTIS_r (CRYPTO 2016). Round r of the paper = MANTIS_r: r forward rounds, middle layer, r backward rounds."""
import numpy as np

from .common import U64, cube_ciphertexts, make_train_data, mix_columns, permute_cells, random_words, sbox_layer

NAME = "MANTIS"
BLOCK_BITS = 64
NR_FULL = 7
NR_MAX = 8

SBOX = np.array([0xC, 0xA, 0xD, 0x3, 0xE, 0xB, 0xF, 0x7, 0x8, 0x9, 0x1, 0x5, 0x0, 0x2, 0x4, 0x6], dtype=U64)
P = [0, 11, 6, 13, 10, 1, 12, 7, 5, 14, 3, 8, 15, 4, 9, 2]   # PermuteCells: output i <- input P[i]
P_INV = [P.index(i) for i in range(16)]
H = [6, 5, 14, 15, 0, 1, 2, 3, 7, 12, 13, 4, 8, 9, 10, 11]   # tweak permutation
MC = [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]  # forward MixColumns (involution)
MC_INV = MC                                                   # backward MixColumns
COLUMNS = [(c, c + 4, c + 8, c + 12) for c in range(4)]
ALPHA = U64(0x243F6A8885A308D3)
RC = [U64(v) for v in (0x13198A2E03707344, 0xA4093822299F31D0, 0x082EFA98EC4E6C89, 0x452821E638D01377,
                       0xBE5466CF34E90C6C, 0xC0AC29B7C97C50DD, 0x3F84D5B5B5470917, 0x9216D5D98979FB1B)]

DIFFS = (0x0000000000000001, 0x0000000000100000, 0x0000010000000000)   # input differences d1, d2, d3


def sub_cells(x):
    return sbox_layer(x, SBOX)


def mix(x):
    return mix_columns(x, MC, COLUMNS)


def mix_inv(x):
    return mix_columns(x, MC_INV, COLUMNS)


def tweak_schedule(t, nr):
    """h(T), h^2(T), ..., h^nr(T)."""
    out = []
    for _ in range(nr):
        t = permute_cells(t, H)
        out.append(t)
    return out


def random_keys(n, rng):
    """Key k0, k1 and a random tweak T per sample."""
    return random_words(n, 64, rng), random_words(n, 64, rng), random_words(n, 64, rng)


def forward(p, key, nr):
    """Whitening, the r forward rounds and the middle layer (SubCells, MixColumns, SubCells)."""
    k0, k1, t = key
    tw = tweak_schedule(t, nr)
    s = np.asarray(p, dtype=U64) ^ k0 ^ k1 ^ t
    for i in range(nr):
        s = mix(permute_cells(sub_cells(s) ^ RC[i] ^ tw[i] ^ k1, P))
    return sub_cells(mix(sub_cells(s))), tw


def backward_round(s, i, tw, k1):
    """Inverse round R_{i+1}^-1."""
    return sub_cells(permute_cells(mix_inv(s), P_INV) ^ tw[i] ^ k1 ^ ALPHA ^ RC[i])


def encrypt(p, key, nr):
    k0, k1, t = key
    s, tw = forward(p, key, nr)
    for i in range(nr - 1, -1, -1):
        s = backward_round(s, i, tw, k1)
    k0p = ((k0 >> U64(1)) | (k0 << U64(63))) ^ (k0 >> U64(63))
    return s ^ k0p ^ k1 ^ ALPHA ^ t


def make_train_data_1st_order(n, nr, diff=DIFFS[0], rng=None):
    return make_train_data(n, nr, [diff], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_2nd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], rng=None):
    return make_train_data(n, nr, [d1, d2], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_3rd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], d3=DIFFS[2], rng=None):
    return make_train_data(n, nr, [d1, d2, d3], encrypt, random_keys, BLOCK_BITS, rng)


def ciphertexts(n, nr, order, rng=None, peel=None):
    return cube_ciphertexts(n, nr, DIFFS[:order], encrypt, random_keys, BLOCK_BITS, rng, peel)


def test_vectors():
    """MANTIS_5 test vector of the specification."""
    a = lambda v: np.array([v], dtype=U64)
    key = (a(0x92F09952C625E3E9), a(0xD7A060F714C0292B), a(0xBA912E6F1055FED2))
    return [int(encrypt(a(0x3B5C77A4921F9718), key, 5)[0]) == 0xD6522035C1C0C6C1]
