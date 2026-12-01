"""Engine of the last-round key recovery with Walsh-feature distinguishers (paper Section 8, Algorithm 2).

The distinguisher D_{d,k} is fitted on d rounds; the attack is on attack_rounds(d) rounds. The last-round key
is split into independent components (Chunk). For every candidate value of a component, every ciphertext is
partially decrypted, the order-k difference of each structure is formed, scored with D_{d,k}, and the scores
are summed over the structures. A component is recovered only if the correct candidate has the unique best score.
"""
import itertools
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from walsh_classifiers import WalshLLR

U64 = np.uint64


class Chunk:
    """A last-round key component and the state bits it determines after partial decryption."""

    def __init__(self, name, n_guess, mask, peel, keyed=True, key_bits=None):
        self.name, self.n_guess, self.mask, self.peel, self.keyed = name, n_guess, int(mask), peel, keyed
        self.key_bits = key_bits if key_bits is not None else int(np.log2(n_guess))


class Adapter:
    """Cipher-specific part: name, ws, cipher, ref_state(p, key, d), attack_rounds(d), chunks, notes."""

    def __init__(self, **kw):
        self.notes = ""
        self.__dict__.update(kw)

    def encrypt(self, p, key, nr):
        return self.cipher.encrypt(p, key, nr)

    def random_keys(self, n, rng):
        return self.cipher.random_keys(n, rng)

    def diffs(self, order):
        return list(self.cipher.DIFFS[:order])


def random_words(n, ws, rng):
    return rng.integers(0, 2 ** ws, n, dtype=U64, endpoint=False)


def cube(p0, diffs):
    blocks = [p0]
    for d in diffs:
        blocks = blocks + [b ^ U64(d) for b in blocks]
    return blocks


def bit_positions(mask, ws):
    """MSB-first indices of the bits set in mask."""
    return [j for j in range(ws) if (mask >> (ws - 1 - j)) & 1]


def to_pm1(words, ws):
    shifts = np.arange(ws - 1, -1, -1, dtype=U64)
    return 1.0 - 2.0 * ((words[..., None] >> shifts) & U64(1)).astype(np.float32)


def linear_inverse(f, ws):
    """Inverse of a key-free GF(2)-linear bijection f on ws-bit words (byte lookup tables)."""
    cols = f(np.array([1 << i for i in range(ws)], dtype=U64))
    M = np.array([[(int(cols[c]) >> r) & 1 for c in range(ws)] for r in range(ws)], dtype=np.uint8)
    a = np.concatenate([M, np.eye(ws, dtype=np.uint8)], axis=1)
    for c in range(ws):
        p = next(r for r in range(c, ws) if a[r, c])
        a[[c, p]] = a[[p, c]]
        for r in range(ws):
            if r != c and a[r, c]:
                a[r] ^= a[c]
    inv_cols = [sum(int(a[r, ws + c]) << r for r in range(ws)) for c in range(ws)]
    lut = np.zeros((ws // 8, 256), dtype=U64)
    for b in range(ws // 8):
        for v in range(256):
            acc = 0
            for k in range(8):
                if (v >> k) & 1:
                    acc ^= inv_cols[8 * b + k]
            lut[b, v] = acc

    def inv(x):
        x = np.asarray(x, dtype=U64)
        out = np.zeros_like(x)
        for b in range(ws // 8):
            out ^= lut[b][((x >> U64(8 * b)) & U64(0xFF)).astype(np.int64)]
        return out

    x = random_words(64, ws, np.random.default_rng(1))
    assert np.array_equal(inv(f(x)), x), "linear_inverse: check failed"
    return inv


def nibble_chunks(ws, sbox_inv, inv_A, key_cells=None):
    """Chunks for C = A(S(x) ^ g), A key-free and linear: one 4-bit candidate per cell, output = that cell of x."""
    sbox_inv = np.asarray(sbox_inv, dtype=U64)
    ncells = ws // 4
    key_cells = list(range(ncells)) if key_cells is None else key_cells
    cache = {}

    def make(cell):
        sh = U64(4 * (ncells - 1 - cell))

        def peel(C, guesses):
            if cache.get("C") is not C:          # cache per ciphertext array
                cache.update(C=C, u=inv_A(C))
            v = ((cache["u"] >> sh) & U64(0xF))[None, :] ^ guesses.astype(U64)[:, None]
            return sbox_inv[v.astype(np.int64)] << sh

        return Chunk(f"cell {cell}", 16, 0xF << int(sh), peel, keyed=cell in key_cells)

    return [make(c) for c in range(ncells)]


def calibration_data(ad, n, d, diffs, rng):
    """Labelled order-k differences in the coordinates of the partially decrypted state."""
    nb = 1 << len(diffs)
    y = rng.integers(0, 2, n).astype(np.uint8)
    key = ad.random_keys(n, rng)
    blocks = cube(random_words(n, ad.ws, rng), diffs)
    for b in blocks[1:]:
        b[y == 0] = random_words(int((y == 0).sum()), ad.ws, rng)
    states = ad.ref_state(np.concatenate(blocks), tuple(np.concatenate([k] * nb) for k in key), d)
    return to_pm1(np.bitwise_xor.reduce(states.reshape(nb, n), axis=0), ad.ws), y


def _chunk_pairs(ad, ch, z, y, max_pairs=20):
    """All bit pairs of a chunk with at most 8 bits, else the max_pairs pairs with the largest bias."""
    pos = bit_positions(ch.mask, ad.ws)
    pairs = list(itertools.combinations(range(len(pos)), 2))
    if len(pos) > 8:
        y1 = y.astype(bool)
        s = z[:, pos]
        bias = np.array([(s[y1, i] * s[y1, j]).mean() - (s[~y1, i] * s[~y1, j]).mean() for i, j in pairs])
        pairs = [pairs[t] for t in np.argsort(-np.abs(bias))[:max_pairs]]
    return pos, pairs


def _features(z, pairs):
    if not pairs:
        return z
    return np.concatenate([z, np.stack([z[..., i] * z[..., j] for i, j in pairs], axis=-1)], axis=-1)


def calibrate(ad, d, order, n_calib=500_000, seed=0):
    """Fit Walsh-LLR on all bits and one logistic regression per chunk (bits + bit pairs of the chunk)."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    z, y = calibration_data(ad, n_calib, d, ad.diffs(order), rng)
    m = int(0.8 * n_calib)
    llr = WalshLLR().fit(z[:m], y[:m])
    models = {}
    for i, ch in enumerate(ad.chunks):
        pos, pairs = _chunk_pairs(ad, ch, z[:m], y[:m])
        models[i] = (pos, pairs, LogisticRegression(max_iter=300, C=1.0).fit(_features(z[:m, pos], pairs), y[:m]))
    return {"d": d, "order": order, "llr": llr, "models": models,
            "acc": llr.accuracy(z[m:], y[m:]), "time": time.perf_counter() - t0}


def true_guesses(ch, C, ref, n_check=256):
    """Candidates for which the partial decryption equals the reference state up to a constant."""
    C, ref = C[:n_check], ref[:n_check]
    hits = []
    for s in range(0, ch.n_guess, 4096):
        g = np.arange(s, min(s + 4096, ch.n_guess))
        x = (ch.peel(C, g) ^ ref[None, :]) & U64(ch.mask)
        hits.extend(g[np.all(x == x[:, :1], axis=1)].tolist())
    if not hits:
        raise RuntimeError(f"{ch.name}: no candidate reproduces the reference state")
    return hits


def score_chunk(ad, ch, C, nb, n_struct, llr, model):
    """Summed Walsh-LLR and logistic-regression scores of every candidate."""
    pos, pairs, lr = model
    shifts = np.array([ad.ws - 1 - j for j in pos], dtype=U64)
    beta = llr.beta[pos]
    batch = max(1, min(ch.n_guess, 2_000_000 // max(1, nb * n_struct)))
    s_llr, s_lr = np.empty(ch.n_guess), np.empty(ch.n_guess)
    for s in range(0, ch.n_guess, batch):
        g = np.arange(s, min(s + batch, ch.n_guess))
        diag = np.bitwise_xor.reduce(ch.peel(C, g).reshape(len(g), nb, n_struct), axis=1)
        z = 1.0 - 2.0 * ((diag[..., None] >> shifts) & U64(1)).astype(np.float32)
        s_llr[s:s + len(g)] = (z @ beta).sum(axis=1)
        s_lr[s:s + len(g)] = (_features(z, pairs) @ lr.coef_[0]).sum(axis=1) + lr.intercept_[0] * n_struct
    return s_llr, s_lr


def rank(scores, truth):
    """Number of wrong candidates scoring at least as high as the correct one (0 = recovered)."""
    best = max(scores[g] for g in truth)
    wrong = np.ones(len(scores), dtype=bool)
    wrong[list(truth)] = False
    return int(np.sum(scores[wrong] >= best - 1e-9 * max(1.0, abs(best))))


def attack(ad, calib, n_struct, seed):
    """One attack under a random key: rank of the correct candidate of every keyed component."""
    rng = np.random.default_rng(seed)
    d, diffs = calib["d"], ad.diffs(calib["order"])
    nb = 1 << len(diffs)
    key = tuple(np.repeat(k, nb * n_struct) for k in ad.random_keys(1, rng))
    p = np.concatenate(cube(random_words(n_struct, ad.ws, rng), diffs))
    C = ad.encrypt(p, key, ad.attack_rounds(d))
    ref = ad.ref_state(p, key, d)           # only used to read off the correct candidate
    out = {"llr": [], "lr": [], "bits": []}
    for i, ch in enumerate(ad.chunks):
        if not ch.keyed:
            continue
        truth = true_guesses(ch, C, ref)
        s_llr, s_lr = score_chunk(ad, ch, C, nb, n_struct, calib["llr"], calib["models"][i])
        out["llr"].append(rank(s_llr, truth))
        out["lr"].append(rank(s_lr, truth))
        out["bits"].append(ch.key_bits)
    return out
