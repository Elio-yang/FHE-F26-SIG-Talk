#!/usr/bin/env python3
"""Worked LWE / Ring-LWE encryption examples.

Writes gen/lwe-macros.tex and gen/tab-lwe-noise.tex.  Parameters are tiny and insecure:
LWE: n = 3, m = 4 public samples, q = 97, t = 4, Delta = floor(q/t) = 24;
RLWE: N = 4, q = 97 (97 = 1 mod 8), t = 4.
Every decryption is checked.  Run from the ckks-note directory.
"""
import os
import random

from ckks import dot, pmul

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "gen")

q, t = 97, 4
DELTA = q // t                      # 24
rng = random.Random(97)


def small(k):
    return [rng.choice([-1, 0, 1]) for _ in range(k)]


def decode_lwe(v):
    """round(t * v / q) mod t for v in [0, q)."""
    return ((t * (v % q) + q // 2) // q) % t  # q is odd, so there are no ties


macros = []


def M(name, val):
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def vec(v):
    return "(" + ",\\ ".join(str(x) for x in v) + ")"


# ------------------------------------------------------------------ LWE
n, m_samples = 3, 4
s = [rng.randrange(q) for _ in range(n)]

# secret-key encryption of m1 = 3 and m2 = 2
def sk_encrypt(msg):
    a = [rng.randrange(q) for _ in range(n)]
    e = rng.choice([-1, 0, 1])
    b = (dot(a, s) + e + DELTA * msg) % q
    return a, b, e


m1, m2 = 3, 2
a1, b1, e1 = sk_encrypt(m1)
a2, b2, e2 = sk_encrypt(m2)
v1 = (b1 - dot(a1, s)) % q
assert decode_lwe(v1) == m1 and (v1 - DELTA * m1 - e1) % q == 0
assert decode_lwe(b2 - dot(a2, s)) == m2
# additive homomorphism
a_sum = [(x + y) % q for x, y in zip(a1, a2)]
b_sum = (b1 + b2) % q
v_sum = (b_sum - dot(a_sum, s)) % q
assert decode_lwe(v_sum) == (m1 + m2) % t

M("lweq", q)
M("lwet", t)
M("lweDelta", DELTA)
M("lwen", n)
M("lwem", m_samples)
M("lwes", vec(s))
M("lweaone", vec(a1))
M("lweeone", e1)
M("lwebone", b1)
M("lweinnerone", dot(a1, s) % q)
M("lwevone", v1)
M("lwedecone", f"{t * v1 / q:.3f}")
M("lweatwo", vec(a2))
M("lweetwo", e2)
M("lwebtwo", b2)
M("lweasum", vec(a_sum))
M("lwebsum", b_sum)
M("lwevsum", v_sum)
M("lwedecsum", f"{t * v_sum / q:.3f}")
M("lwemone", m1)
M("lwemtwo", m2)
M("lwemsum", (m1 + m2) % t)

# public-key (Regev) encryption
A = [[rng.randrange(q) for _ in range(n)] for _ in range(m_samples)]
e_pk = small(m_samples)
b_pk = [(dot(row, s) + e) % q for row, e in zip(A, e_pk)]
msg = 2
# For this worked example, resample until at least two rows contribute.
r = [rng.randrange(2) for _ in range(m_samples)]
while sum(r) < 2:
    r = [rng.randrange(2) for _ in range(m_samples)]
ep = rng.choice([-1, 0, 1])
c1 = [sum(r[i] * A[i][j] for i in range(m_samples)) % q for j in range(n)]
c2 = (dot(r, b_pk) + ep + DELTA * msg) % q
vp = (c2 - dot(c1, s)) % q
noise_pk = dot(r, e_pk) + ep
assert (vp - DELTA * msg - noise_pk) % q == 0 and decode_lwe(vp) == msg
M("lwedecpk", f"{t * vp / q:.3f}")

M("lweA", r"\begin{pmatrix}" + r"\\".join("&".join(str(x) for x in row) for row in A) + r"\end{pmatrix}")
M("lweepk", vec(e_pk))
M("lwebpk", vec(b_pk))
M("lwer", vec(r))
M("lweeprime", ep)
M("lwemsg", msg)
M("lwecone", vec(c1))
M("lwectwo", c2)
M("lwevpk", vp)
M("lwenoisepk", noise_pk)
M("lwebound", f"{q / (2 * t):.3f}")


def noise_row(label, mu, noise, v):
    """Measure displacement from q*mu/t. Work in units of 1/(2t) until display."""
    assert (v - DELTA * mu - noise) % q == 0
    offset = t * noise - (q % t) * mu
    margin = q - 2 * abs(offset)
    assert margin > 0 and decode_lwe(v) == mu
    return f"{label} & {mu} & {noise} & {v} & {offset/t:.2f} & {margin/(2*t):.3f} " + r"\\"


wraps, sum_msg = divmod(m1 + m2, t)
sum_noise = e1 + e2 - wraps * (q % t)
noise_rows = [
    noise_row("Secret key", m1, e1, v1),
    noise_row("Public key", msg, noise_pk, vp),
    noise_row("Secret-key sum", sum_msg, sum_noise, v_sum),
]
# Check the uniform budget for every message and the first failing negative error.
for mu in range(t):
    for noise in range(-11, 12):
        assert decode_lwe(DELTA * mu + noise) == mu
assert decode_lwe(DELTA * 3 - 11) == 3
assert decode_lwe(DELTA * 3 - 12) == 2

# ------------------------------------------------------------------ RLWE
N = 4


def padd(*ps):
    return [sum(c) for c in zip(*ps)]


def modq(p):
    return [x % q for x in p]


rs = small(N)
while sum(abs(x) for x in rs) < 3:
    rs = small(N)
ra = [rng.randrange(q) for _ in range(N)]
re_ = small(N)
rm = [1, 2, 3, 0]

# secret-key RLWE encryption
c0 = modq(padd(pmul([-x for x in ra], rs), re_, [DELTA * x for x in rm]))
c1r = ra
dec = modq(padd(c0, pmul(c1r, rs)))
assert modq(dec) == modq(padd([DELTA * x for x in rm], re_))
rdec = [decode_lwe(x) for x in dec]
assert rdec == rm

M("rlweN", N)
M("rlwes", vec(rs))
M("rlwea", vec(ra))
M("rlwee", vec(re_))
M("rlwem", vec(rm))
M("rlwecz", vec(c0))
M("rlwedec", vec(dec))
M("rlwescaled", vec([f"{t * x / q:.2f}" for x in dec]))

# public-key RLWE (LPR) encryption
pe = small(N)
pb = modq(padd(pmul([-x for x in ra], rs), pe))            # pk = (b, a)
u, f0, f1 = small(N), small(N), small(N)
while sum(abs(x) for x in u) < 2:
    u = small(N)
pc0 = modq(padd(pmul(pb, u), f0, [DELTA * x for x in rm]))
pc1 = modq(padd(pmul(ra, u), f1))
pdec = modq(padd(pc0, pmul(pc1, rs)))
pnoise = padd(pmul(pe, u), f0, pmul(f1, rs))
assert modq(pdec) == modq(padd([DELTA * x for x in rm], pnoise))
assert [decode_lwe(x) for x in pdec] == rm

M("rlwepe", vec(pe))
M("rlwepb", vec(pb))
M("rlweu", vec(u))
M("rlwefz", vec(f0))
M("rlwefo", vec(f1))
M("rlwepcz", vec(pc0))
M("rlwepco", vec(pc1))
M("rlwepdec", vec(pdec))
M("rlwepnoise", vec(pnoise))
M("rlwepscaled", vec([f"{t * x / q:.2f}" for x in pdec]))

os.makedirs(GEN, exist_ok=True)
with open(os.path.join(GEN, "lwe-macros.tex"), "w") as f:
    f.write("% generated by code/toy_lwe.py -- do not edit\n" + "\n".join(macros) + "\n")
with open(os.path.join(GEN, "tab-lwe-noise.tex"), "w") as f:
    f.write("% generated by code/toy_lwe.py -- do not edit\n" + "\n".join(noise_rows) + "\n")
print("\n".join(macros))
