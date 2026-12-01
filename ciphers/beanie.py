"""BEANIE (32-bit block, ToSC 2025/4): data path with independent random round keys."""
import numpy as np

from .common import U64, cube_ciphertexts, make_train_data, mix_columns, permute_cells, random_words, sbox_layer

NAME = "BEANIE"
BLOCK_BITS = 32
N_CELLS = 8
NR_FULL = 5
MAX_ROUNDS = 12

SBOX = np.array([0x0, 0x4, 0x2, 0xB, 0xA, 0xC, 0x9, 0x8, 0x5, 0xF, 0xD, 0x3, 0x7, 0x1, 0x6, 0xE], dtype=U64)
SR = [0, 5, 2, 7, 4, 1, 6, 3]                       # ShiftRows: output cell i <- input cell SR[i]
MC = [[0x2, 0x1, 0x1, 0x9], [0x1, 0x4, 0xF, 0x1], [0xD, 0x9, 0x4, 0x1], [0x1, 0xD, 0x1, 0x2]]  # MDS over GF(2^4)
COLUMNS = [(0, 1, 2, 3), (4, 5, 6, 7)]              # 4x2 state, column-major cells

DIFFS = (0x090090E0, 0x00300000, 0x00003000)        # input differences d1, d2, d3


def sub_cells(x):
    return sbox_layer(x, SBOX, N_CELLS)


def shift_rows(x):
    return permute_cells(x, SR, N_CELLS)


def mix(x):
    return mix_columns(x, MC, COLUMNS, N_CELLS)


def random_keys(n, rng):
    """Independent random round keys k_0 .. k_MAX_ROUNDS."""
    return tuple(random_words(n, 32, rng) for _ in range(MAX_ROUNDS + 1))


def encrypt(p, key, nr):
    """nr - 1 full rounds (ART, SC, SR, MC), a last round without MC, and a final key."""
    s = np.asarray(p, dtype=U64)
    for i in range(nr - 1):
        s = mix(shift_rows(sub_cells(s ^ key[i])))
    return shift_rows(sub_cells(s ^ key[nr - 1])) ^ key[nr]


def make_train_data_1st_order(n, nr, diff=DIFFS[0], rng=None):
    return make_train_data(n, nr, [diff], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_2nd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], rng=None):
    return make_train_data(n, nr, [d1, d2], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_3rd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], d3=DIFFS[2], rng=None):
    return make_train_data(n, nr, [d1, d2, d3], encrypt, random_keys, BLOCK_BITS, rng)


def ciphertexts(n, nr, order, rng=None, peel=None):
    """The 2^order ciphertext words per sample and the labels."""
    return cube_ciphertexts(n, nr, DIFFS[:order], encrypt, random_keys, BLOCK_BITS, rng, peel)


def test_vectors():
    """Test vector 1 of the specification (round keys given)."""
    rk = [0xBEEDFF0F, 0xF8A29AFC, 0x9369AB08, 0x7391F5D3, 0x464F65F3, 0xE0F85EDB]
    key = tuple(np.array([v], dtype=U64) for v in rk)
    return [int(encrypt(np.array([0], dtype=U64), key, 5)[0]) == 0xDA46F4D3]
