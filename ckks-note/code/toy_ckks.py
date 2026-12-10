#!/usr/bin/env python3
"""Toy RNS-CKKS used as the running example of the notes.

Pure Python (no numpy).  Every RNS/NTT result is cross-checked against a
big-integer reference, and the script writes the numbers that the notes use:

    gen/toy-macros.tex   \\newcommand macros (parameters, decoded values, ...)
    gen/tab-*.tex        tabular bodies included by the chapters
    gen/toy.json         raw values (used by code/test_kernels.cpp)

Run from the ckks-note directory:  python3 code/toy_ckks.py
Parameters are deliberately tiny and insecure.
"""
import cmath
import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "gen")

# ---------------------------------------------------------------- parameters
N = 8                      # ring degree, X^N + 1
n = N // 2                 # number of complex slots
TWO_N = 2 * N
DELTA = 2 ** 10            # default scale
Z1 = [1, 2, 3, 4]
Z2 = [5, 6, 7, 8]
SEED = 2026

# modulus chain Q_3 = q0 q1 q2 q3 (rescale drops q3 first), special primes P
Q_CHAIN = [65537, 1153, 977, 1009]
P_SPECIAL = [8737, 8753]
DNUM = 2                   # number of key-switching digits
ALPHA = 2                  # primes per digit
L = len(Q_CHAIN) - 1       # top level


def is_prime(x):
    if x < 2:
        return False
    i = 2
    while i * i <= x:
        if x % i == 0:
            return False
        i += 1
    return True


for _q in Q_CHAIN + P_SPECIAL:
    assert is_prime(_q) and _q % TWO_N == 1, _q


def prod(xs):
    r = 1
    for x in xs:
        r *= x
    return r


def find_psi(q):
    """Smallest primitive 2N-th root of unity mod q (psi^N = -1)."""
    for x in range(2, q):
        if pow(x, N, q) == q - 1:
            return x
    raise ValueError(q)


PSI = {q: find_psi(q) for q in Q_CHAIN + P_SPECIAL}


def center(x, m):
    x %= m
    return x - m if x > m // 2 else x


# ------------------------------------------------------- polynomial helpers
def pmul(a, b, m=None):
    """Negacyclic schoolbook product in Z[X]/(X^N+1) (optionally mod m)."""
    r = [0] * N
    for i in range(N):
        for j in range(N):
            k = i + j
            if k < N:
                r[k] += a[i] * b[j]
            else:
                r[k - N] -= a[i] * b[j]
    return [x % m for x in r] if m else r


def padd(a, b, m=None):
    r = [x + y for x, y in zip(a, b)]
    return [x % m for x in r] if m else r


def psub(a, b, m=None):
    r = [x - y for x, y in zip(a, b)]
    return [x % m for x in r] if m else r


def pcenter(a, m):
    return [center(x, m) for x in a]


def automorphism_coeff(a, g):
    """a(X) -> a(X^g) in Z[X]/(X^N+1)."""
    r = [0] * N
    for j, c in enumerate(a):
        k = (g * j) % TWO_N
        if k < N:
            r[k] += c
        else:
            r[k - N] -= c
    return r


# ---------------------------------------------------------------- NTT
def ntt(a, q):
    """Natural-order negacyclic NTT: A_k = a(psi^(2k+1)) mod q."""
    psi = PSI[q]
    return [sum(a[j] * pow(psi, (2 * k + 1) * j, q) for j in range(N)) % q
            for k in range(N)]


def intt(A, q):
    psi_inv = pow(PSI[q], -1, q)
    n_inv = pow(N, -1, q)
    return [n_inv * sum(A[k] * pow(psi_inv, (2 * k + 1) * j, q)
                        for k in range(N)) % q for j in range(N)]


def bitrev(i, bits):
    return int(format(i, f"0{bits}b")[::-1], 2)


LOGN = N.bit_length() - 1


def psi_rev_table(q):
    """Twiddles psi^{brv(i)} in bit-reversed order (as used by CT NTT)."""
    psi = PSI[q]
    return [pow(psi, bitrev(i, LOGN), q) for i in range(N)]


def ntt_ct_inplace(a, q):
    """Cooley-Tukey negacyclic NTT, output in bit-reversed order."""
    a = list(a)
    tw = psi_rev_table(q)
    t = N
    m = 1
    while m < N:
        t //= 2
        for i in range(m):
            j1 = 2 * i * t
            S = tw[m + i]
            for j in range(j1, j1 + t):
                U, V = a[j], a[j + t] * S % q
                a[j], a[j + t] = (U + V) % q, (U - V) % q
        m *= 2
    return a


def auto_perm(g):
    """NTT-domain automorphism: out[k] = in[perm[k]] with 2perm+1 = g(2k+1)."""
    return [((g * (2 * k + 1)) % TWO_N - 1) // 2 for k in range(N)]


# ------------------------------------------------------------- RNS-NTT polys
class RPoly:
    """A polynomial in double-CRT form: one NTT-domain limb per prime."""

    def __init__(self, basis, limbs):
        self.basis = list(basis)
        self.limbs = [list(x) for x in limbs]

    @staticmethod
    def from_int(a, basis):
        return RPoly(basis, [ntt([x % q for x in a], q) for q in basis])

    def coeff_limbs(self):
        return [intt(A, q) for A, q in zip(self.limbs, self.basis)]

    def to_int(self):
        """CRT back to centered integer coefficients (big ints)."""
        M = prod(self.basis)
        cl = self.coeff_limbs()
        out = []
        for j in range(N):
            x = 0
            for i, q in enumerate(self.basis):
                Mi = M // q
                x += cl[i][j] * Mi * pow(Mi, -1, q)
            out.append(center(x, M))
        return out

    def _zip(self, other, f):
        assert self.basis == other.basis
        return RPoly(self.basis, [[f(x, y, q) for x, y in zip(A, B)]
                                  for A, B, q in zip(self.limbs, other.limbs,
                                                     self.basis)])

    def __add__(self, o):
        return self._zip(o, lambda x, y, q: (x + y) % q)

    def __sub__(self, o):
        return self._zip(o, lambda x, y, q: (x - y) % q)

    def __mul__(self, o):
        return self._zip(o, lambda x, y, q: x * y % q)

    def restrict(self, basis):
        idx = [self.basis.index(q) for q in basis]
        return RPoly(basis, [self.limbs[i] for i in idx])

    def auto(self, g):
        perm = auto_perm(g)
        return RPoly(self.basis, [[A[perm[k]] for k in range(N)]
                                  for A in self.limbs])


def bconv(coeff_limbs, src, dst, record=None):
    """Fast basis conversion of coefficient-form limbs from basis src to dst.

    Returns limbs mod each prime of dst; the represented integer is
    x + u*prod(src) with 0 <= u < len(src).
    """
    M = prod(src)
    yhat = []
    for i, q in enumerate(src):
        Mi = M // q
        c = pow(Mi, -1, q)
        yhat.append([x * c % q for x in coeff_limbs[i]])
    out = []
    for p in dst:
        row = []
        for j in range(N):
            row.append(sum(yhat[i][j] * ((M // q) % p)
                           for i, q in enumerate(src)) % p)
        out.append(row)
    if record is not None:
        record["yhat"] = yhat
        record["table"] = [[(M // q) % p for q in src] for p in dst]
    return out


# ---------------------------------------------------------------- encoding
ZETA = cmath.exp(1j * math.pi / N)
SLOT_EXP = [pow(5, j, TWO_N) for j in range(n)]          # 1, 5, 9, 13
SLOT_ROOTS = [ZETA ** e for e in SLOT_EXP]


def encode_real(z, scale):
    """sigma^{-1}(scale * z_full) before rounding (real coefficients)."""
    coeffs = []
    for k in range(N):
        s = sum(scale * z[j] * SLOT_ROOTS[j] ** (-k) for j in range(n))
        coeffs.append((2.0 / N) * s.real)
    return coeffs


def encode(z, scale):
    return [round(c) for c in encode_real(z, scale)]


def decode(p, scale):
    return [sum(p[k] * SLOT_ROOTS[j] ** k for k in range(N)) / scale
            for j in range(n)]


# ---------------------------------------------------------------- keys
rng = random.Random(SEED)


def ternary():
    return [rng.choice([-1, 0, 1]) for _ in range(N)]


def uniform(m):
    return [rng.randrange(m) for _ in range(N)]


BASIS_L = Q_CHAIN[:]                 # level-3 basis
BASIS_PQ = Q_CHAIN + P_SPECIAL       # key-switching basis
Q_L = prod(BASIS_L)
P = prod(P_SPECIAL)
DIGITS = [Q_CHAIN[j * ALPHA:(j + 1) * ALPHA] for j in range(DNUM)]

s = ternary()
while sum(abs(x) for x in s) < 5:    # avoid a degenerate toy key
    s = ternary()

a_pk = uniform(Q_L)
e_pk = ternary()
b_pk = padd(pmul([-x for x in a_pk], s), e_pk, Q_L)     # b = -a s + e
assert psub(padd(b_pk, pmul(a_pk, s), Q_L), e_pk, Q_L) == [0] * N


def gadget(j):
    """g_j = P * Qhat_j * [Qhat_j^{-1}]_{Q_j}  (mod P*Q_L)."""
    Qj = prod(DIGITS[j])
    Qhat = Q_L // Qj
    return P * Qhat * pow(Qhat, -1, Qj)


def make_evk(s_old, name):
    """Hybrid key-switching key for s_old -> s, one (b_j, a_j) per digit."""
    PQ = P * Q_L
    key = []
    for j in range(DNUM):
        a = uniform(PQ)
        e = ternary()
        g = gadget(j)
        b = padd(padd(pmul([-x for x in a], s), e),
                 [g * x for x in s_old], PQ)
        key.append({"b": b, "a": a, "e": e,
                    "b_rns": RPoly.from_int(b, BASIS_PQ),
                    "a_rns": RPoly.from_int(a, BASIS_PQ)})
    return {"name": name, "digits": key, "s_old": s_old}


s2 = pmul(s, s)
RLK = make_evk(s2, "rlk")
G1, G2 = pow(5, 1, TWO_N), pow(5, 2, TWO_N)            # rotation by 1 and 2
GK = {G1: make_evk(automorphism_coeff(s, G1), "gk1"),
      G2: make_evk(automorphism_coeff(s, G2), "gk2")}


# ---------------------------------------------------------------- ciphertexts
class Ct:
    def __init__(self, c0, c1, scale, extra=None):
        self.c0, self.c1, self.scale = c0, c1, scale
        self.c2 = extra

    @property
    def basis(self):
        return self.c0.basis

    @property
    def level(self):
        return len(self.basis) - 1


S_RNS = {}


def s_rns(basis):
    key = tuple(basis)
    if key not in S_RNS:
        S_RNS[key] = RPoly.from_int(s, basis)
    return S_RNS[key]


def encrypt(p, scale, record=None):
    u, e0, e1 = ternary(), ternary(), ternary()
    c0 = padd(padd(pmul(b_pk, u), e0), p, Q_L)
    c1 = padd(pmul(a_pk, u), e1, Q_L)
    ct = Ct(RPoly.from_int(c0, BASIS_L), RPoly.from_int(c1, BASIS_L), scale)
    if record is not None:
        record.update(u=u, e0=e0, e1=e1, c0=c0, c1=c1)
    return ct


def decrypt(ct):
    S = s_rns(ct.basis)
    m = ct.c0 + ct.c1 * S
    if ct.c2 is not None:
        m = m + ct.c2 * S * S
    return m.to_int()


def dec_decode(ct):
    return decode(decrypt(ct), ct.scale)


# ------------------------------------------------------------ key switching
def key_switch(d, evk, record=None):
    """Hybrid key switching of d (NTT form, basis Q_l) with key evk.

    Returns (k0, k1) over Q_l with k0 + k1 s ~= d * s_old.
    """
    basis_q = d.basis
    basis_ext = basis_q + P_SPECIAL
    d_coeff = d.coeff_limbs()                                # INTT (all limbs)
    acc0 = RPoly(basis_ext, [[0] * N for _ in basis_ext])
    acc1 = RPoly(basis_ext, [[0] * N for _ in basis_ext])
    rec_digits = []
    for j in range(DNUM):
        dig = [q for q in DIGITS[j] if q in basis_q]
        if not dig:
            continue
        src = [d_coeff[basis_q.index(q)] for q in dig]
        others = [q for q in basis_ext if q not in dig]
        rec = {}
        conv = bconv(src, dig, others, rec)                  # ModUp
        limbs = []
        for q in basis_ext:
            if q in dig:
                limbs.append(d.limbs[basis_q.index(q)])      # already NTT form
            else:
                limbs.append(ntt(conv[others.index(q)], q))  # NTT new limbs
        dtil = RPoly(basis_ext, limbs)
        kb = evk["digits"][j]["b_rns"].restrict(basis_ext)
        ka = evk["digits"][j]["a_rns"].restrict(basis_ext)
        acc0 = acc0 + dtil * kb                              # KeyMult
        acc1 = acc1 + dtil * ka
        # the ModUp slack u: dtil = d_j + u * Q_j (coefficient-wise)
        Qj = prod(dig)
        dj_int = []
        for c in range(N):
            x = 0
            for i, q in enumerate(dig):
                Mi = Qj // q
                x += src[i][c] * Mi * pow(Mi, -1, q)
            dj_int.append(x % Qj)
        dtil_int = RPoly(basis_ext, limbs).to_int()
        dtil_int = [x % prod(basis_ext) for x in dtil_int]
        u = [(t - x) // Qj for t, x in zip(dtil_int, dj_int)]
        rec_digits.append({"primes": dig, "others": others, "src": src,
                           "conv": conv, "dj": dj_int, "u": u,
                           "table": rec["table"]})
    out = []
    rec_md = []
    for acc in (acc0, acc1):                                 # ModDown
        pl = [intt(acc.limbs[basis_ext.index(p)], p) for p in P_SPECIAL]
        conv = bconv(pl, P_SPECIAL, basis_q)
        limbs = []
        for i, q in enumerate(basis_q):
            pinv = pow(P, -1, q)
            ch = ntt(conv[i], q)
            limbs.append([(x - y) * pinv % q
                          for x, y in zip(acc.limbs[i], ch)])
        out.append(RPoly(basis_q, limbs))
        rec_md.append({"p_coeff": pl, "conv": conv})
    if record is not None:
        record.update(digits=rec_digits, moddown=rec_md,
                      acc0=acc0, acc1=acc1)
    return out[0], out[1]


def ks_error(d, k0, k1, s_old):
    """Error of k0 + k1 s - d s_old (centered, mod Q_l)."""
    M = prod(d.basis)
    lhs = padd(k0.to_int(), pmul(k1.to_int(), s), M)
    rhs = pmul(d.to_int(), s_old, M)
    return pcenter(psub(lhs, rhs, M), M)


# ------------------------------------------------------------ evaluation ops
def cadd(x, y):
    assert x.basis == y.basis
    return Ct(x.c0 + y.c0, x.c1 + y.c1, x.scale)


def tensor(x, y):
    d0 = x.c0 * y.c0
    d1 = x.c0 * y.c1 + x.c1 * y.c0
    d2 = x.c1 * y.c1
    return d0, d1, d2


def relin(d0, d1, d2, scale, record=None):
    k0, k1 = key_switch(d2, RLK, record)
    return Ct(d0 + k0, d1 + k1, scale)


def rescale_poly(c, record=None):
    """(c - [c]_{q_l}) / q_l in RNS-NTT form; drops the last limb."""
    ql = c.basis[-1]
    last = [center(x, ql) for x in intt(c.limbs[-1], ql)]    # INTT + center
    new_basis = c.basis[:-1]
    limbs = []
    for i, q in enumerate(new_basis):
        r = ntt([x % q for x in last], q)                    # NTT under q_i
        inv = pow(ql, -1, q)
        limbs.append([(x - y) * inv % q for x, y in zip(c.limbs[i], r)])
    if record is not None:
        record.append({"last_centered": last})
    return RPoly(new_basis, limbs)


def rescale(ct, record=None):
    ql = ct.basis[-1]
    return Ct(rescale_poly(ct.c0, record), rescale_poly(ct.c1, record),
              ct.scale / ql)


def rotate(ct, g, record=None):
    c0g, c1g = ct.c0.auto(g), ct.c1.auto(g)
    k0, k1 = key_switch(c1g, GK[g], record)
    return Ct(c0g + k0, k1, ct.scale)


def pmult_const(ct, pt_poly, pt_scale):
    pr = RPoly.from_int(pt_poly, ct.basis)
    return Ct(ct.c0 * pr, ct.c1 * pr, ct.scale * pt_scale)


def drop_to(ct, basis):
    return Ct(ct.c0.restrict(basis), ct.c1.restrict(basis), ct.scale)


# ================================================================== RUN
R = {}            # everything worth printing

# --- encoding
p1_real, p2_real = encode_real(Z1, DELTA), encode_real(Z2, DELTA)
p1, p2 = encode(Z1, DELTA), encode(Z2, DELTA)
R["p1_real"], R["p2_real"], R["p1"], R["p2"] = p1_real, p2_real, p1, p2
R["enc_err1"] = max(abs(a - b) for a, b in zip(decode(p1, DELTA), Z1))
R["unscaled1"] = encode_real(Z1, 1.0)
R["unscaled2"] = encode_real(Z2, 1.0)

# --- plaintext algebra check: multiplying plaintext polys multiplies slots
pp = pmul(p1, p2)
assert all(abs(v - z1 * z2) < 0.05
           for v, z1, z2 in zip(decode(pp, DELTA * DELTA), Z1, Z2))

# --- RNS / NTT of p1
R["p1_rns"] = [[x % q for x in p1] for q in BASIS_L]
R["p1_ntt"] = [ntt(r, q) for r, q in zip(R["p1_rns"], BASIS_L)]
R["p2_rns"] = [[x % q for x in p2] for q in BASIS_L]
R["p2_ntt"] = [ntt(r, q) for r, q in zip(R["p2_rns"], BASIS_L)]
# NTT domain multiplication check (one limb)
qq = Q_CHAIN[1]
prod_ntt = [x * y % qq for x, y in zip(R["p1_ntt"][1], R["p2_ntt"][1])]
assert intt(prod_ntt, qq) == [x % qq for x in pp]
# CT NTT (bit-reversed) agrees with natural-order NTT
for q in BASIS_PQ:
    nat = ntt([x % q for x in p1], q)
    ct_ = ntt_ct_inplace([x % q for x in p1], q)
    assert ct_ == [nat[bitrev(k, LOGN)] for k in range(N)]

# --- encryption
rec1, rec2 = {}, {}
ct1 = encrypt(p1, DELTA, rec1)
ct2 = encrypt(p2, DELTA, rec2)
R["rec1"] = rec1
R["dec1"], R["dec2"] = decrypt(ct1), decrypt(ct2)
R["noise1"] = psub(R["dec1"], p1)
R["noise2"] = psub(R["dec2"], p2)
R["z1_dec"], R["z2_dec"] = dec_decode(ct1), dec_decode(ct2)

# --- addition
ct_add = cadd(ct1, ct2)
R["add_dec"] = dec_decode(ct_add)

# --- multiplication: tensor, relin, rescale
d0, d1, d2 = tensor(ct1, ct2)
ct3 = Ct(d0, d1, DELTA * DELTA, extra=d2)          # degree-2 ciphertext
R["tensor_dec"] = dec_decode(ct3)
R["d2_coeff_limbs"] = d2.coeff_limbs()
ks_rec = {}
ct_rl = relin(d0, d1, d2, DELTA * DELTA, ks_rec)
R["ks_rec"] = ks_rec
R["ks_err"] = ks_error(d2, ct_rl.c0 - d0, ct_rl.c1 - d1, s2)
R["relin_dec"] = dec_decode(ct_rl)
rs_rec = []
ct_mul = rescale(ct_rl, rs_rec)
R["rs_rec"] = rs_rec
R["mul_dec"] = dec_decode(ct_mul)
R["mul_scale"] = ct_mul.scale
# big-int check of rescale: round(c / q3)
for before, after in ((ct_rl.c0, ct_mul.c0), (ct_rl.c1, ct_mul.c1)):
    bi = before.to_int()
    ai = after.to_int()
    q3 = Q_CHAIN[-1]
    Ml = prod(after.basis)
    exp = [center(round(x / q3) if abs(x / q3 - round(x / q3)) != 0.5 else
                  (x - center(x, q3)) // q3, Ml) for x in bi]
    assert ai == exp

# --- rotations: inner product via rotate-and-add
rot_rec = {}
ct_r2 = rotate(ct_mul, G2, rot_rec)
R["rot2_dec"] = dec_decode(ct_r2)
t1 = cadd(ct_mul, ct_r2)
R["t1_dec"] = dec_decode(t1)
ct_r1 = rotate(t1, G1)
R["rot1_dec"] = dec_decode(ct_r1)
t2 = cadd(t1, ct_r1)
R["inner_dec"] = dec_decode(t2)
R["rot_rec"] = rot_rec
# NTT-domain automorphism equals coefficient-domain automorphism
for q in BASIS_L:
    a_ = [x % q for x in p1]
    assert [ntt(a_, q)[k] for k in auto_perm(G1)] == \
        ntt([x % q for x in automorphism_coeff(p1, G1)], q)
# rotation by 1 really is a left shift of the slots
rot_check = decode(automorphism_coeff(p1, G1), DELTA)
assert all(abs(rot_check[j] - Z1[(j + 1) % n]) < 0.05 for j in range(n))

# --- plaintext-constant multiplication + rescale: mean = 70 / 4
pt_quarter = encode([0.25] * n, DELTA)
R["pt_quarter"] = pt_quarter
ct_mean_pre = pmult_const(t2, pt_quarter, DELTA)
R["mean_pre_dec"] = dec_decode(ct_mean_pre)
ct_mean = rescale(ct_mean_pre)
R["mean_dec"] = dec_decode(ct_mean)
R["mean_scale"] = ct_mean.scale

# --- normalise for bootstrapping: multiply by 1/32, rescale -> level 0
pt_norm = encode([1 / 32] * n, DELTA)
R["pt_norm"] = pt_norm
ct_lvl0 = rescale(pmult_const(ct_mean, pt_norm, DELTA))
R["lvl0_dec"] = dec_decode(ct_lvl0)
R["lvl0_scale"] = ct_lvl0.scale
R["lvl0_plain"] = decrypt(ct_lvl0)

# --- bootstrapping, ModRaise: lift (c0, c1) mod q0 to Q_3
q0 = Q_CHAIN[0]
c0_small = ct_lvl0.c0.to_int()       # centered mod q0
c1_small = ct_lvl0.c1.to_int()
t_poly = padd(c0_small, pmul(c1_small, s))          # over Z: m + q0 I
ct_raised = Ct(RPoly.from_int(c0_small, BASIS_L),
               RPoly.from_int(c1_small, BASIS_L), ct_lvl0.scale)
assert decrypt(ct_raised) == t_poly                  # |t| < Q_3/2
I_poly = [(t - m) // q0 for t, m in zip(t_poly, R["lvl0_plain"])]
assert all((t - m) % q0 == 0 for t, m in zip(t_poly, R["lvl0_plain"]))
R["c0_small"], R["c1_small"] = c0_small, c1_small
R["t_poly"], R["I_poly"] = t_poly, I_poly
R["raised_dec"] = decode(t_poly, ct_lvl0.scale)

# CoeffToSlot (in the clear): slot j <- (t_j + i t_{j+n}) / q0
c2s = [complex(t_poly[j], t_poly[j + n]) / q0 for j in range(n)]
R["c2s"] = c2s


def evalmod_exact(t):
    return q0 / (2 * math.pi) * math.sin(2 * math.pi * t / q0)


K_BOUND = max(abs(x) for x in I_poly) + 1
COS_DEG, DOUBLE = 8, 3


def evalmod_poly(t):
    """sin via cos Taylor (degree COS_DEG) + DOUBLE double-angle steps."""
    y = t / q0
    theta = 2 * math.pi * (y - 0.25) / 2 ** DOUBLE
    c = sum((-1) ** k * theta ** (2 * k) / math.factorial(2 * k)
            for k in range(COS_DEG // 2 + 1))
    for _ in range(DOUBLE):
        c = 2 * c * c - 1
    return q0 / (2 * math.pi) * c


R["evalmod_exact"] = [evalmod_exact(t) for t in t_poly]
R["evalmod_poly"] = [evalmod_poly(t) for t in t_poly]
R["boot_dec_exact"] = decode([round(x) for x in R["evalmod_exact"]],
                             ct_lvl0.scale)
R["boot_dec_poly"] = decode([round(x) for x in R["evalmod_poly"]],
                            ct_lvl0.scale)

# ================================================================== OUTPUT
os.makedirs(GEN, exist_ok=True)


def fnum(x, d=2):
    if isinstance(x, complex):
        if abs(x.imag) < 5e-4:
            x = x.real
        else:
            return f"{x.real:.{d}f}{'+' if x.imag >= 0 else '-'}{abs(x.imag):.{d}f}i"
    s_ = f"{x:.{d}f}"
    return "0." + "0" * d if s_ in ("-0." + "0" * d,) else s_


def vec(v, d=3):
    return "(" + ",\\ ".join(fnum(x, d) for x in v) + ")"


def rvec(v, d=2):
    return "(" + ",\\ ".join(f"{(x.real if isinstance(x, complex) else x):.{d}f}" for x in v) + ")"


def maximag(v):
    return max(abs(x.imag) if isinstance(x, complex) else 0.0 for x in v)


def ivec(v):
    return "(" + ",\\ ".join(str(x) for x in v) + ")"


macros = []


def M(name, val):
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


M("toyN", N)
M("toyn", n)
M("toyDelta", DELTA)
for i, q in enumerate(Q_CHAIN):
    M("toyq" + "abcd"[i], f"{q:,}".replace(",", "{,}"))
    M("toyqraw" + "abcd"[i], q)
    M("toypsi" + "abcd"[i], PSI[q])
for i, p in enumerate(P_SPECIAL):
    M("toyp" + "ab"[i], f"{p:,}".replace(",", "{,}"))
    M("toypsip" + "ab"[i], PSI[p])
M("toyQL", f"{Q_L:,}".replace(",", "{,}"))
M("toyP", f"{P:,}".replace(",", "{,}"))
M("toylogQL", f"{math.log2(Q_L):.1f}")
M("toylogP", f"{math.log2(P):.1f}")
M("toyDigitA", f"{prod(DIGITS[0]):,}".replace(",", "{,}"))
M("toyDigitB", f"{prod(DIGITS[1]):,}".replace(",", "{,}"))
M("toys", ivec(s))
M("toysHW", sum(abs(x) for x in s))
_hw = sum(abs(x) for x in s)
M("toyIbound", (f"{(_hw + 1) // 2}" if (_hw + 1) % 2 == 0 else f"{(_hw + 1) / 2:.1f}"))
M("toypone", ivec(p1))
M("toyptwo", ivec(p2))
M("toyponereal", vec(p1_real, 2))
M("toyptworeal", vec(p2_real, 2))
M("toyunscaledone", vec(R["unscaled1"], 4))
M("toyunscaledtwo", vec(R["unscaled2"], 4))
M("toyencerr", f"{R['enc_err1']:.4f}")
M("toynoiseone", ivec(R["noise1"]))
M("toynoisetwo", ivec(R["noise2"]))
M("toyzonedec", vec(R["z1_dec"]))
M("toyztwodec", vec(R["z2_dec"]))
M("toyadddec", vec(R["add_dec"]))
M("toytensordec", vec(R["tensor_dec"]))
M("toyrelindec", vec(R["relin_dec"]))
M("toymuldec", vec(R["mul_dec"]))
M("toymulscale", f"{R['mul_scale']:.2f}")
M("toyrottwodec", vec(R["rot2_dec"]))
M("toytonedec", vec(R["t1_dec"]))
M("toyrotonedec", vec(R["rot1_dec"]))
M("toyinnerdec", vec(R["inner_dec"]))
M("toyptquarter", ivec(pt_quarter))
M("toymeanpredec", vec(R["mean_pre_dec"]))
M("toymeandec", vec(R["mean_dec"]))
M("toymeanscale", f"{R['mean_scale']:.2f}")
M("toyptnorm", ivec(pt_norm))
M("toylvlzerodec", vec(R["lvl0_dec"], 4))
M("toylvlzeroscale", f"{R['lvl0_scale']:.2f}")
M("toylvlzeroplain", ivec(R["lvl0_plain"]))
M("toyIpoly", ivec(I_poly))
M("toyKbound", K_BOUND)
M("toyIbar", max(abs(x) for x in I_poly))
M("toycosdeg", COS_DEG)
M("toydouble", DOUBLE)
M("toybootdecexact", vec(R["boot_dec_exact"], 4))
M("toybootdecpoly", vec(R["boot_dec_poly"], 4))
M("toyksmaxerr", max(abs(x) for x in R["ks_err"]))
M("toykserr", ivec(R["ks_err"]))
M("toygone", G1)
M("toygtwo", G2)
M("toyautoperm", ivec(auto_perm(G1)))
M("toyautopermtwo", ivec(auto_perm(G2)))
M("toyslotexp", ivec(SLOT_EXP))
M("toyrsdelta", f"{DELTA * DELTA / Q_CHAIN[-1]:.2f}")

for key, name in [("z1_dec", "toyzonedec"), ("z2_dec", "toyztwodec"),
                  ("add_dec", "toyadddec"), ("tensor_dec", "toytensordec"),
                  ("relin_dec", "toyrelindec"), ("mul_dec", "toymuldec"),
                  ("rot2_dec", "toyrottwodec"), ("t1_dec", "toytonedec"),
                  ("rot1_dec", "toyrotonedec"), ("inner_dec", "toyinnerdec"),
                  ("mean_pre_dec", "toymeanpredec"), ("mean_dec", "toymeandec")]:
    M(name + "re", rvec(R[key]))
    M(name + "im", f"{maximag(R[key]):.2f}")
M("toylvlzerodecre", rvec(R["lvl0_dec"], 4))
M("toybootdecexactre", rvec(R["boot_dec_exact"], 4))
M("toybootdecpolyre", rvec(R["boot_dec_poly"], 4))
M("toyctwos", "(" + ",\\ ".join(f"{x.real:.4f}{'+' if x.imag >= 0 else '-'}{abs(x.imag):.4f}i" for x in c2s) + ")")

with open(os.path.join(GEN, "toy-macros.tex"), "w") as f:
    f.write("% generated by code/toy_ckks.py -- do not edit\n")
    f.write("\n".join(macros) + "\n")


def limb_table(rows, basis, label_fmt="\\bmod {}", hl=None):
    """Body of a tabular: one row per limb, N columns."""
    out = []
    for r, q in zip(rows, basis):
        name = label_fmt.format(f"{q:,}".replace(",", "{,}"))
        cells = [str(x) for x in r]
        out.append(f"${name}$ & " + " & ".join(cells) + " \\\\")
    return "\n".join(out) + "\n"


def write(name, text):
    with open(os.path.join(GEN, name), "w") as f:
        f.write("% generated by code/toy_ckks.py -- do not edit\n" + text)


write("tab-p1-rns.tex", limb_table(R["p1_rns"], BASIS_L))
write("tab-p1-ntt.tex", limb_table(R["p1_ntt"], BASIS_L))
write("tab-p2-rns.tex", limb_table(R["p2_rns"], BASIS_L))
write("tab-p2-ntt.tex", limb_table(R["p2_ntt"], BASIS_L))
write("tab-ct1-c0.tex", limb_table(ct1.c0.limbs, BASIS_L))
write("tab-ct1-c1.tex", limb_table(ct1.c1.limbs, BASIS_L))
write("tab-d2-coeff.tex", limb_table(R["d2_coeff_limbs"], BASIS_L))

# key-switching digits (relinearisation) -------------------------------
dg = ks_rec["digits"]
lines = []
for j, d in enumerate(dg):
    lines.append(f"\\multicolumn{{{N + 1}}}{{l}}{{\\textit{{digit }}$j={j}$: "
                 f"primes $\\{{{', '.join(map(str, d['primes']))}\\}}$, "
                 f"ModUp to $\\{{{', '.join(map(str, d['others']))}\\}}$}}\\\\")
    for r, q in zip(d["src"], d["primes"]):
        lines.append(f"$\\bmod {q}$ (input) & " + " & ".join(map(str, r)) + " \\\\")
    for r, q in zip(d["conv"], d["others"]):
        lines.append(f"$\\bmod {q}$ (new) & " + " & ".join(map(str, r)) + " \\\\")
    lines.append(f"slack $u$ & " + " & ".join(map(str, d["u"])) + " \\\\")
    if j + 1 < len(dg):
        lines.append("\\midrule")
write("tab-modup.tex", "\n".join(lines) + "\n")

# rescale ----------------------------------------------------------------
write("tab-rescale.tex",
      "$[c_0]_{q_3}$ & " + " & ".join(map(str, rs_rec[0]["last_centered"]))
      + " \\\\\n$[c_1]_{q_3}$ & "
      + " & ".join(map(str, rs_rec[1]["last_centered"])) + " \\\\\n")

# bootstrapping -----------------------------------------------------------
rows = []
for j in range(N):
    rows.append(f"{j} & {R['lvl0_plain'][j]} & {t_poly[j]} & {I_poly[j]} & "
                f"{R['evalmod_exact'][j]:.1f} & {R['evalmod_poly'][j]:.1f} \\\\")
write("tab-boot.tex", "\n".join(rows) + "\n")

# encoding table ---------------------------------------------------------
rows = []
for k in range(N):
    rows.append(f"$X^{{{k}}}$ & {R['unscaled1'][k]:.4f} & {p1_real[k]:.2f} & "
                f"{p1[k]} & {R['unscaled2'][k]:.4f} & {p2_real[k]:.2f} & "
                f"{p2[k]} \\\\")
write("tab-encode.tex", "\n".join(rows) + "\n")

# twiddles / psi
write("tab-psi.tex", "\n".join(
    f"${q:,}$ & {PSI[q]} & {pow(PSI[q], N, q)} & {psi_rev_table(q)} \\\\"
    .replace(",", "{,}", 1) for q in BASIS_PQ) + "\n")

# --------------------------------------------------- json for kernel tests
J = {
    "N": N, "chain": Q_CHAIN, "special": P_SPECIAL,
    "psi": {str(q): PSI[q] for q in BASIS_PQ},
    "psi_rev": {str(q): psi_rev_table(q) for q in BASIS_PQ},
    "p1_rns": R["p1_rns"], "p2_rns": R["p2_rns"],
    "p1_ntt_bitrev": [[R["p1_ntt"][i][bitrev(k, LOGN)] for k in range(N)]
                      for i in range(len(BASIS_L))],
    "auto_perm_g5": auto_perm(G1),
    "d2_coeff": R["d2_coeff_limbs"],
    "modup_digit1_src": dg[1]["src"], "modup_digit1_primes": dg[1]["primes"],
    "modup_digit1_dst": dg[1]["others"], "modup_digit1_out": dg[1]["conv"],
    "rescale_in_c0": [[x for x in A] for A in ct_rl.c0.limbs],
    "rescale_out_c0": [[x for x in A] for A in ct_mul.c0.limbs],
}
with open(os.path.join(GEN, "toy.json"), "w") as f:
    json.dump(J, f)


# --------------------------------------------------- C header for kernel tests
def psi_inv_rev_table(q):
    pinv = pow(PSI[q], -1, q)
    return [pow(pinv, bitrev(i, LOGN), q) for i in range(N)]


def carr(name, rows, ctype="uint32_t"):
    flat = [x for r in rows for x in (r if isinstance(r, list) else [r])]
    return (f"static const {ctype} {name}[{len(flat)}] = {{"
            + ", ".join(str(x) for x in flat) + "};\n")


def brv_rows(rows):
    return [[r[bitrev(k, LOGN)] for k in range(N)] for r in rows]


hdr = ["// generated by code/toy_ckks.py -- do not edit\n#pragma once\n",
       f"static const int TOY_N = {N};\n",
       carr("CHAIN", Q_CHAIN), carr("SPECIAL", P_SPECIAL),
       carr("PSI_REV", [psi_rev_table(q) for q in BASIS_PQ]),
       carr("PSI_INV_REV", [psi_inv_rev_table(q) for q in BASIS_PQ]),
       carr("N_INV", [pow(N, -1, q) for q in BASIS_PQ]),
       carr("P1_RNS", R["p1_rns"]), carr("P2_RNS", R["p2_rns"]),
       carr("P1_NTT_BITREV", J["p1_ntt_bitrev"]),
       carr("P1_NTT_NAT", R["p1_ntt"]),
       carr("P1_AUTO5_NTT_NAT",
            [ntt([x % q for x in automorphism_coeff(p1, G1)], q)
             for q in BASIS_L]),
       carr("MODUP_SRC", dg[1]["src"]), carr("MODUP_SRC_PRIMES", dg[1]["primes"]),
       carr("MODUP_DST_PRIMES", dg[1]["others"]), carr("MODUP_OUT", dg[1]["conv"]),
       carr("RESCALE_IN_C0_BITREV", brv_rows(ct_rl.c0.limbs)),
       carr("RESCALE_OUT_C0_BITREV", brv_rows(ct_mul.c0.limbs)),
       ]
with open(os.path.join(GEN, "toy_data.h"), "w") as f:
    f.write("".join(hdr))

# ------------------------------------------------------------- summary
print("primes", Q_CHAIN, P_SPECIAL, "psi", PSI)
print("s =", s)
print("p1 =", p1, " p2 =", p2)
print("noise1", R["noise1"], "noise2", R["noise2"])
print("z1 dec", vec(R["z1_dec"]))
print("add  ", vec(R["add_dec"]))
print("tensor", vec(R["tensor_dec"]))
print("relin", vec(R["relin_dec"]), "ks err", R["ks_err"])
print("mul  ", vec(R["mul_dec"]), "scale", R["mul_scale"])
print("rot2 ", vec(R["rot2_dec"]))
print("t1   ", vec(R["t1_dec"]))
print("inner", vec(R["inner_dec"]))
print("mean ", vec(R["mean_dec"]), "scale", R["mean_scale"])
print("lvl0 ", vec(R["lvl0_dec"], 4), "scale", R["lvl0_scale"])
print("lvl0 plain", R["lvl0_plain"])
print("t = m + q0 I", t_poly, "I", I_poly)
print("evalmod exact", [round(x, 1) for x in R["evalmod_exact"]])
print("evalmod poly ", [round(x, 1) for x in R["evalmod_poly"]])
print("boot dec exact", vec(R["boot_dec_exact"], 4))
print("boot dec poly ", vec(R["boot_dec_poly"], 4))
for d in dg:
    print("digit", d["primes"], "u", d["u"])
