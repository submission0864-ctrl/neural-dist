"""The nine constructions of paper Section 6: one round function in three structures with three matrices.

64-bit state of 16 nibbles (cell 0 = most significant), SKINNY S-box, independent random round keys
(no key schedule, no constants). Round function on w nibbles: F_w(x, k) = MC(SR_w(S(x ^ k))).
  spn      F_16 on the 4x4 state, SR_16 = ShiftRows of SKINNY
  feistel  (L, R) -> (R, L ^ F_8(R)), halves of 4x2 nibbles, SR_8 swaps the two cells of rows 1 and 3
  gfn      Type-II, 4 branches of 16 bits: (X0, X1, X2, X3) -> (X1 ^ F_4(X0), X2, X3 ^ F_4(X2), X0)
"""
from os import urandom

import numpy as np

STRUCTURES = ("spn", "feistel", "gfn")
SBOX = np.array([0xC, 0x6, 0x9, 0x0, 0x1, 0xA, 0x2, 0xB, 0x3, 0x8, 0x5, 0xD, 0x4, 0xE, 0x7, 0xF], dtype=np.uint8)
MATRICES = {
    "skinny": [[1, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]],                          # branch number 2
    "mantis": [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]],                          # branch number 4
    "led": [[0x4, 0x1, 0x2, 0x2], [0x8, 0x6, 0x5, 0x6], [0xB, 0xE, 0xA, 0x9], [0x2, 0x2, 0xF, 0xB]],  # branch number 5
}
SR = {16: [0, 1, 2, 3, 7, 4, 5, 6, 10, 11, 8, 9, 13, 14, 15, 12],
      8: [2 * r + (c + r) % 2 for r in range(4) for c in range(2)],
      4: [0, 1, 2, 3]}


def gf16_mul(a, b, poly=0x13):
    r = 0
    for _ in range(4):
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x10:
            a ^= poly
    return r


MUL = np.array([[gf16_mul(a, b) for b in range(16)] for a in range(16)], dtype=np.uint8)


def mix(x, matrix):
    """Multiply every column of a row-major (N, 4 * cols) nibble array by the matrix."""
    cols = x.shape[1] // 4
    out = np.empty_like(x)
    for c in range(cols):
        v = [x[:, r * cols + c] for r in range(4)]
        for r in range(4):
            acc = np.zeros_like(v[0])
            for k in range(4):
                if matrix[r][k]:
                    acc ^= MUL[matrix[r][k]][v[k]]
            out[:, r * cols + c] = acc
    return out


def round_function(x, k, matrix):
    """F_w(x, k) = MC(SR_w(S(x ^ k)))."""
    return mix(SBOX[x ^ k][:, SR[x.shape[1]]], MATRICES[matrix])


def key_nibbles(structure):
    return 16 if structure == "spn" else 8


def one_round(x, k, structure, matrix):
    """One round on an (N, 16) nibble state with an (N, key_nibbles) round key."""
    if structure == "spn":
        return round_function(x, k, matrix)
    if structure == "feistel":
        L, R = x[:, :8], x[:, 8:]
        return np.concatenate([R, L ^ round_function(R, k, matrix)], axis=1)
    X0, X1, X2, X3 = x[:, 0:4], x[:, 4:8], x[:, 8:12], x[:, 12:16]
    return np.concatenate([X1 ^ round_function(X0, k[:, :4], matrix), X2,
                           X3 ^ round_function(X2, k[:, 4:], matrix), X0], axis=1)


def random_nibbles(n, m):
    return (np.frombuffer(urandom(n * m), dtype=np.uint8) & 0xF).reshape(n, m)


def int_to_cells(v):
    """64-bit integer -> (16,) nibbles, cell 0 = most significant."""
    return np.array([(v >> (4 * (15 - i))) & 0xF for i in range(16)], dtype=np.uint8)


def cells_to_bits(x):
    """(N, 16) nibbles -> (N, 64) bits, MSB first."""
    return ((x[:, :, None] >> np.array([3, 2, 1, 0], dtype=np.uint8)) & 1).reshape(len(x), 64).astype(np.uint8)


def cube_corners(p0, diffs):
    """The 2^k plaintexts p0 ^ (XOR of a subset of diffs)."""
    out = [p0]
    for d in diffs:
        out = out + [p ^ int_to_cells(d) for p in out]
    return out


def encrypt_corners(corners, nr, structure, matrix):
    """Encrypt several plaintext batches under the same fresh random round keys."""
    s = [c.copy() for c in corners]
    for _ in range(nr):
        k = random_nibbles(len(s[0]), key_nibbles(structure))
        s = [one_round(x, k, structure, matrix) for x in s]
    return s


def make_train_data(n, nr, diffs, structure, matrix):
    """Neural-distinguisher input: label 1 = structure p ^ subsets(diffs), label 0 = random plaintexts."""
    y = np.frombuffer(urandom(n), dtype=np.uint8) & 1
    corners = cube_corners(random_nibbles(n, 16), diffs)
    for c in corners[1:]:
        c[y == 0] = random_nibbles(int((y == 0).sum()), 16)
    cts = encrypt_corners(corners, nr, structure, matrix)
    return np.concatenate([cells_to_bits(c) for c in cts], axis=1), y


def branch_number(matrix):
    best = 9
    for x in range(1, 1 << 16):
        v = [(x >> (4 * i)) & 0xF for i in range(4)]
        y = [0] * 4
        for r in range(4):
            for k in range(4):
                y[r] ^= gf16_mul(matrix[r][k], v[k])
        best = min(best, sum(t != 0 for t in v) + sum(t != 0 for t in y))
    return best


if __name__ == "__main__":
    print("branch numbers:", {m: branch_number(M) for m, M in MATRICES.items()}, "(2, 4, 5)")
    for s in STRUCTURES:
        for m in MATRICES:
            x = random_nibbles(1 << 16, 16)
            k = np.repeat(random_nibbles(1, key_nibbles(s)), len(x), axis=0)
            w = np.uint64(16) ** np.arange(15, -1, -1, dtype=np.uint64)
            same = len(np.unique(one_round(x, k, s, m).astype(np.uint64) @ w)) == len(np.unique(x.astype(np.uint64) @ w))
            print(f"  {s:8s} {m:7s} one round is injective on 2^16 random inputs: {same}")
