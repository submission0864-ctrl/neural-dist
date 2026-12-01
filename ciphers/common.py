"""Helpers shared by all cipher modules."""
import numpy as np

U64 = np.uint64


def gf16_mul(a, b, poly=0x13):
    """Multiplication in GF(2^4) modulo x^4 + x + 1."""
    r = 0
    for _ in range(4):
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x10:
            a ^= poly
    return r


# MUL[c][x] = c * x in GF(2^4)
MUL = np.array([[gf16_mul(a, b) for b in range(16)] for a in range(16)], dtype=U64)


def get_cells(x, n_cells=16):
    """Split words into 4-bit cells, cell 0 = most significant nibble."""
    return [(x >> U64(4 * (n_cells - 1 - i))) & U64(0xF) for i in range(n_cells)]


def set_cells(cells):
    """Inverse of get_cells."""
    n = len(cells)
    out = np.zeros_like(cells[0])
    for i, c in enumerate(cells):
        out |= (c & U64(0xF)) << U64(4 * (n - 1 - i))
    return out


def permute_cells(x, perm, n_cells=16):
    """Output cell i = input cell perm[i]."""
    c = get_cells(x, n_cells)
    return set_cells([c[perm[i]] for i in range(n_cells)])


def sbox_layer(x, sbox, n_cells=16):
    """Apply a 4-bit S-box to every cell."""
    return set_cells([sbox[c] for c in get_cells(x, n_cells)])


def mix_cells(cells, matrix, columns):
    """Multiply every column (4 cell indices) by a 4x4 matrix over GF(2^4)."""
    out = list(cells)
    for col in columns:
        v = [cells[i] for i in col]
        for r in range(4):
            acc = np.zeros_like(v[0])
            for k in range(4):
                c = int(matrix[r][k])
                if c == 1:
                    acc = acc ^ v[k]
                elif c:
                    acc = acc ^ MUL[c][v[k]]
            out[col[r]] = acc
    return out


def mix_columns(x, matrix, columns, n_cells=16):
    """mix_cells on packed words."""
    return set_cells(mix_cells(get_cells(x, n_cells), matrix, columns))


def gf2_inverse(matrix):
    """Inverse of a binary 4x4 matrix over GF(2)."""
    n = len(matrix)
    a = np.concatenate([np.array(matrix, dtype=np.uint8) % 2, np.eye(n, dtype=np.uint8)], axis=1)
    for c in range(n):
        p = next(r for r in range(c, n) if a[r, c])
        a[[c, p]] = a[[p, c]]
        for r in range(n):
            if r != c and a[r, c]:
                a[r] ^= a[c]
    return a[:, n:].astype(np.int64)


def inverse_sbox(sbox):
    inv = np.zeros(16, dtype=U64)
    inv[np.asarray(sbox, dtype=np.int64)] = np.arange(16, dtype=U64)
    return inv


def byte_sbox(sbox):
    """S-box applied to both nibbles of a byte (256-entry table)."""
    s = [int(v) for v in sbox]
    return np.array([(s[b >> 4] << 4) | s[b & 0xF] for b in range(256)], dtype=U64)


def sbox_layer_bytes(x, table256):
    """Apply a byte S-box table to the 8 bytes of 64-bit words."""
    out = np.zeros_like(x)
    for j in range(8):
        out |= table256[((x >> U64(8 * j)) & U64(0xFF)).astype(np.int64)] << U64(8 * j)
    return out


def bit_permutation_lut(table):
    """Byte lookup tables for a 64-bit permutation: bit i moves to bit table[i] (bit 0 = LSB)."""
    lut = np.zeros((8, 256), dtype=U64)
    for j in range(8):
        for v in range(256):
            out = 0
            for b in range(8):
                if (v >> b) & 1:
                    out |= 1 << int(table[8 * j + b])
            lut[j, v] = out
    return lut


def apply_bit_permutation(x, lut):
    out = np.zeros_like(x)
    for j in range(8):
        out |= lut[j][((x >> U64(8 * j)) & U64(0xFF)).astype(np.int64)]
    return out


def random_words(n, bits, rng):
    """n uniform random words of `bits` bits."""
    return rng.integers(0, 1 << bits, n, dtype=U64, endpoint=False) if bits < 64 \
        else rng.integers(0, 2 ** 64, n, dtype=U64, endpoint=False)


def cube_plaintexts(p0, diffs):
    """The 2^k plaintexts p0 ^ (XOR of a subset of diffs); index bit i selects diffs[i]."""
    blocks = [p0]
    for d in diffs:
        blocks = blocks + [b ^ U64(d) for b in blocks]
    return blocks


def cube_ciphertexts(n, nr, diffs, encrypt, random_keys, bits, rng=None, peel=None):
    """Order-k samples (k = len(diffs)), one key per sample.

    Label 1: the 2^k plaintexts of the structure. Label 0: 2^k independent random plaintexts.
    Returns the list of 2^k ciphertext arrays and the labels.
    """
    rng = np.random.default_rng(rng)
    y = rng.integers(0, 2, n, dtype=np.uint8)
    key = random_keys(n, rng)
    pts = cube_plaintexts(random_words(n, bits, rng), diffs)
    rand = y == 0
    for p in pts[1:]:
        p[rand] = random_words(int(rand.sum()), bits, rng)
    cts = [encrypt(p, key, nr) for p in pts]
    if peel is not None:
        cts = [peel(c) for c in cts]
    return cts, y


def to_bits(words, bits):
    """List of word arrays -> (n, len(words) * bits) uint8 matrix, MSB first."""
    cols = []
    for w in words:
        b = np.unpackbits(np.asarray(w, dtype=">u8").view(np.uint8).reshape(-1, 8), axis=1)
        cols.append(b[:, 64 - bits:])
    return np.concatenate(cols, axis=1)


def make_train_data(n, nr, diffs, encrypt, random_keys, bits, rng=None):
    """Neural-distinguisher input (Gohr format): the 2^k ciphertexts as bits, and the labels."""
    cts, y = cube_ciphertexts(n, nr, diffs, encrypt, random_keys, bits, rng)
    return to_bits(cts, bits), y
