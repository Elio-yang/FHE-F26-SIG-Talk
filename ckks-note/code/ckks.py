"""Insecure N=8 RNS-CKKS arithmetic for the tutorial. No file I/O or global RNG.

RPoly.limbs holds natural-order NTT rows. The direct transforms and schoolbook
product are intentionally small enough to check against the equations by hand.
"""
import cmath
import math
from dataclasses import dataclass
from math import prod

N = 8
SLOTS = N // 2
TWO_N = 2 * N
LOGN = N.bit_length() - 1
DELTA = 2**10
Q_CHAIN = [65537, 1153, 977, 1009]  # drop the rightmost prime first
P_SPECIAL = [8737, 8753]
BASIS_PQ = Q_CHAIN + P_SPECIAL
Q_L, P = prod(Q_CHAIN), prod(P_SPECIAL)
ALPHA = 2  # primes per digit
DIGITS = [Q_CHAIN[i:i + ALPHA] for i in range(0, len(Q_CHAIN), ALPHA)]
SLOT_EXP = [pow(5, j, TWO_N) for j in range(SLOTS)]
SLOT_ROOTS = [cmath.exp(1j * math.pi * e / N) for e in SLOT_EXP]


def center(x, modulus):
    x %= modulus
    return x - modulus if x > modulus // 2 else x


def pmul(a, b):
    """Negacyclic product over the integers, with X^degree = -1."""
    degree = len(a)
    assert len(b) == degree
    result = [0] * degree
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if i + j < degree:
                result[i + j] += x * y
            else:
                result[i + j - degree] -= x * y
    return result


def automorphism_coeff(a, g):
    """Substitute X^g for X. Every wrap past degree N negates a term."""
    assert g % 2 == 1
    result = [0] * N
    for j, x in enumerate(a):
        k = g * j % TWO_N
        result[k % N] = x if k < N else -x
    return result


def encode_real(z, scale):
    """Inverse complex embedding, before coefficient rounding."""
    assert len(z) == SLOTS
    return [(2 * scale / N) * sum(value * root**(-k)
                                  for value, root in zip(z, SLOT_ROOTS)).real
            for k in range(N)]


def encode(z, scale=DELTA):
    return [round(c) for c in encode_real(z, scale)]


def decode(coeffs, scale):
    return [sum(c * root**k for k, c in enumerate(coeffs)) / scale
            for root in SLOT_ROOTS]


def find_psi(q):
    """Smallest primitive 2N-th root modulo the prime q, for N a power of two."""
    return next(x for x in range(2, q) if pow(x, N, q) == q - 1)


PSI = {q: find_psi(q) for q in BASIS_PQ}


def ntt(coeffs, q):
    """Evaluate at the odd powers of psi in natural order."""
    return [sum(c * pow(PSI[q], (2*k + 1)*j, q)
                for j, c in enumerate(coeffs)) % q for k in range(N)]


def intt(values, q):
    n_inv = pow(N, -1, q)
    return [n_inv * sum(v * pow(PSI[q], -(2*k + 1)*j, q)
                        for k, v in enumerate(values)) % q for j in range(N)]


def bitrev(i):
    return int(f"{i:0{LOGN}b}"[::-1], 2)


def psi_rev_table(q, inverse=False):
    root = pow(PSI[q], -1, q) if inverse else PSI[q]
    return [pow(root, bitrev(i), q) for i in range(N)]


def ntt_ct(coeffs, q):
    """Same butterfly schedule as ntt.cuh. Output position i holds point br(i)."""
    a = coeffs.copy()
    twiddles = psi_rev_table(q)
    for stage in range(LOGN):
        groups = 2**stage
        stride = N // (2 * groups)
        for group in range(groups):
            w = twiddles[groups + group]
            start = 2 * group * stride
            for j in range(start, start + stride):
                u, v = a[j], w * a[j + stride]
                a[j], a[j + stride] = (u + v) % q, (u - v) % q
    return a


def auto_perm(g):
    """Gather map for X -> X^g in natural NTT order."""
    assert g % 2 == 1
    return [(g * (2*k + 1) % TWO_N - 1) // 2 for k in range(N)]


def crt_terms(rows, basis):
    """Return the scaled rows y_i and weights Q/q_i used by both CRT and BConv."""
    assert len(rows) == len(basis)
    modulus = prod(basis)
    weights = [modulus // q for q in basis]
    scaled = []
    for row, q, weight in zip(rows, basis, weights):
        inv = pow(weight, -1, q)
        scaled.append([x * inv % q for x in row])
    return scaled, weights


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def bconv(rows, src, dst):
    """Fast BConv on coefficient rows. Skip reduction by the source product Q.

    Each output column represents x + u*Q with 0 <= x < Q and 0 <= u < len(src).
    The same u applies to every destination prime in that column.
    """
    scaled, weights = crt_terms(rows, src)
    table = [[weight % p for weight in weights] for p in dst]
    return [[dot(row, column) % p for column in zip(*scaled)]
            for row, p in zip(table, dst)]


@dataclass
class RPoly:
    """One natural-order NTT row per prime, in basis order."""
    basis: list
    limbs: list

    @classmethod
    def from_int(cls, coeffs, basis):
        assert len(coeffs) == N
        return cls(basis, [ntt(coeffs, q) for q in basis])

    def coeff_limbs(self):
        return [intt(row, q) for row, q in zip(self.limbs, self.basis)]

    def to_int(self):
        """Client-side CRT. Unlike BConv, this chooses a centered representative."""
        scaled, weights = crt_terms(self.coeff_limbs(), self.basis)
        modulus = prod(self.basis)
        return [center(dot(weights, column), modulus) for column in zip(*scaled)]

    def _combine(self, other, operation):
        assert self.basis == other.basis
        rows = [[operation(x, y) % q for x, y in zip(a, b)]
                for q, a, b in zip(self.basis, self.limbs, other.limbs)]
        return RPoly(self.basis, rows)

    def __add__(self, other):
        return self._combine(other, lambda x, y: x + y)

    def __mul__(self, other):
        return self._combine(other, lambda x, y: x * y)

    def restrict(self, basis):
        return RPoly(basis, [self.limbs[self.basis.index(q)] for q in basis])

    def auto(self, g):
        perm = auto_perm(g)
        return RPoly(self.basis, [[row[k] for k in perm] for row in self.limbs])


# Keys and encryption ---------------------------------------------------------
def ternary(rng):
    return [rng.choice([-1, 0, 1]) for _ in range(N)]


def key_pair(rng, secret, basis, message):
    """An RLWE pair (b, a) with b + a*s = message + e."""
    modulus = prod(basis)
    a = [rng.randrange(modulus) for _ in range(N)]
    error = ternary(rng)
    b = [m + e - x for m, e, x in zip(message, error, pmul(a, secret))]
    return RPoly.from_int(b, basis), RPoly.from_int(a, basis)


def gadget(digit):
    """CRT selector g_j, equal to one on the digit and zero on other chain primes."""
    modulus = prod(digit)
    weight = Q_L // modulus
    return weight * pow(weight, -1, modulus)


def make_evk(rng, secret, old_secret):
    return [key_pair(rng, secret, BASIS_PQ, [P * gadget(digit) * x for x in old_secret])
            for digit in DIGITS]


@dataclass
class Ct:
    c0: RPoly
    c1: RPoly
    scale: float

    @property
    def basis(self):
        return self.c0.basis

    def decrypt(self, secret):
        s = RPoly.from_int(secret, self.basis)
        return (self.c0 + self.c1 * s).to_int()

    def __add__(self, other):
        if self.scale != other.scale or self.basis != other.basis:
            raise ValueError("addition requires the same scale and active primes")
        return Ct(self.c0 + other.c0, self.c1 + other.c1, self.scale)


def encrypt(rng, public_key, plaintext, scale=DELTA):
    b, a = public_key
    u, e0, e1 = [RPoly.from_int(ternary(rng), b.basis) for _ in range(3)]
    p = RPoly.from_int(plaintext, b.basis)
    return Ct(b * u + e0 + p, a * u + e1, scale)


# Hybrid key switching -------------------------------------------------------
def mod_up(d):
    """Expand each active digit. Reuse its original NTT rows, transform only new ones."""
    basis = d.basis + P_SPECIAL
    coeffs = dict(zip(d.basis, d.coeff_limbs()))
    original = dict(zip(d.basis, d.limbs))
    for digit in DIGITS:
        src = [q for q in digit if q in d.basis]
        if not src:
            continue
        dst = [q for q in basis if q not in src]
        converted = bconv([coeffs[q] for q in src], src, dst)
        rows = {q: ntt(row, q) for q, row in zip(dst, converted)}
        rows.update({q: original[q] for q in src})
        yield RPoly(basis, [rows[q] for q in basis])


def divide_after_subtract(c, divisor, basis, remainders):
    """Compute (c - r) / divisor on retained limbs. r is in coefficient form."""
    rows = []
    for q, row, r in zip(basis, c.restrict(basis).limbs, remainders):
        inv = pow(divisor, -1, q)
        rows.append([(x - y) * inv % q for x, y in zip(row, ntt(r, q))])
    return RPoly(basis, rows)


def mod_down(acc, basis):
    """The fast BConv remainder may differ from the centered one by multiples of P."""
    special = acc.restrict(P_SPECIAL).coeff_limbs()
    remainders = bconv(special, P_SPECIAL, basis)
    return divide_after_subtract(acc, P, basis, remainders)


def key_switch(d, evk):
    """Replace d*s_old by k0 + k1*s using the active prefix of the chain."""
    assert d.basis == Q_CHAIN[:len(d.basis)] and len(evk) == len(DIGITS)
    basis = d.basis + P_SPECIAL
    acc0 = acc1 = RPoly.from_int([0] * N, basis)
    for digit, (b, a) in zip(mod_up(d), evk):
        acc0 = acc0 + digit * b.restrict(basis)
        acc1 = acc1 + digit * a.restrict(basis)
    return mod_down(acc0, d.basis), mod_down(acc1, d.basis)


def tensor(x, y):
    return x.c0 * y.c0, x.c0 * y.c1 + x.c1 * y.c0, x.c1 * y.c1


def relin(product, rlk, scale):
    d0, d1, d2 = product
    k0, k1 = key_switch(d2, rlk)
    return Ct(d0 + k0, d1 + k1, scale)


def rotate(ct, g, rotation_key):
    k0, k1 = key_switch(ct.c1.auto(g), rotation_key)
    return Ct(ct.c0.auto(g) + k0, k1, ct.scale)


def pmult(ct, plaintext, scale=DELTA):
    p = RPoly.from_int(plaintext, ct.basis)
    return Ct(ct.c0 * p, ct.c1 * p, ct.scale * scale)


def last_centered(c):
    q = c.basis[-1]
    return [center(x, q) for x in intt(c.limbs[-1], q)]


def rescale_poly(c):
    """Use the centered remainder to round each coefficient to nearest."""
    basis = c.basis[:-1]
    return divide_after_subtract(c, c.basis[-1], basis, [last_centered(c)] * len(basis))


def rescale(ct):
    if len(ct.basis) == 1:
        raise ValueError("no rescaling prime left at level zero")
    return Ct(rescale_poly(ct.c0), rescale_poly(ct.c1), ct.scale / ct.basis[-1])
