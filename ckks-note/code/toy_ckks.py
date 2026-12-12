#!/usr/bin/env python3
"""Run the tutorial example and regenerate gen/ with Python 3.9+.

The keys and randomness are deterministic and insecure. Only ModRaise uses
ciphertext arithmetic during the bootstrap. The remaining steps run in the clear.
"""
import math
import random
from dataclasses import dataclass

from ckks import (
    DELTA, N, Q_CHAIN, SLOTS, TWO_N, Ct, RPoly, decode, encode, encode_real,
    automorphism_coeff, encrypt, key_pair, make_evk, pmul, pmult, relin, rescale,
    rotate, tensor, ternary,
)

Z1, Z2 = [1, 2, 3, 4], [5, 6, 7, 8]
G1, G2 = 5, pow(5, 2, TWO_N)
COS_DEG, DOUBLINGS = 8, 3
Q0 = Q_CHAIN[0]


def difference(a, b):
    return [x - y for x, y in zip(a, b)]


def max_error(actual, target):
    return max(map(abs, difference(actual, target)))


@dataclass
class Step:
    """The actual decryption and the ideal, unrounded slot computation."""
    phase: list
    scale: float
    target: list

    @property
    def slots(self):
        return decode(self.phase, self.scale)

    @property
    def coefficient_error(self):
        return max_error(self.phase, encode_real(self.target, self.scale))

    @property
    def error(self):
        return max_error(self.slots, self.target)


@dataclass
class Example:
    secret: list
    p1: list
    p2: list
    ct1: Ct
    d2: RPoly
    relinearized: Ct
    product: Ct
    steps: dict
    raised: list
    overflow: list
    packed: list
    sine: list


def evalmod(y):
    """Approximate sin(2*pi*y)/(2*pi) with a short cosine and double angles."""
    angle = math.tau * (y - 0.25) / 2**DOUBLINGS
    cosine = sum((-1)**k * angle**(2*k) / math.factorial(2*k)
                 for k in range(COS_DEG // 2 + 1))
    for _ in range(DOUBLINGS):
        cosine = 2 * cosine**2 - 1
    return cosine / math.tau


def mod_raise(ct):
    """Lift the centered components separately, without using the secret."""
    assert ct.basis == [Q0]
    return Ct(RPoly.from_int(ct.c0.to_int(), Q_CHAIN),
              RPoly.from_int(ct.c1.to_int(), Q_CHAIN), ct.scale)


def clear_bootstrap(raised, scale):
    """Model the two linear transforms and EvalMod, without integer rounding."""
    # CoeffToSlot: invert the complex embedding on the raised message.
    coeffs = encode_real(decode(raised, scale), scale)
    packed = [complex(x, y) / Q0 for x, y in zip(coeffs[:SLOTS], coeffs[SLOTS:])]

    # EvalMod acts on the two real channels separately.
    reduced = [complex(evalmod(w.real), evalmod(w.imag)) for w in packed]

    # SlotToCoeff: decode the two halves at the original scale in Step.slots.
    recovered = [Q0 * w.real for w in reduced] + [Q0 * w.imag for w in reduced]
    return packed, recovered


def run_example(seed=2026):
    rng = random.Random(seed)
    secret = ternary(rng)
    while sum(map(abs, secret)) < 5:
        secret = ternary(rng)
    pk = key_pair(rng, secret, Q_CHAIN, [0] * N)
    rlk = make_evk(rng, secret, pmul(secret, secret))
    gk = {g: make_evk(rng, secret, automorphism_coeff(secret, g)) for g in (G1, G2)}

    steps = {}

    def record(name, ct, target):
        steps[name] = Step(ct.decrypt(secret), ct.scale, target)

    p1, p2 = encode(Z1), encode(Z2)
    ct1, ct2 = encrypt(rng, pk, p1), encrypt(rng, pk, p2)
    record("z1", ct1, Z1)
    record("z2", ct2, Z2)
    record("add", ct1 + ct2, [x + y for x, y in zip(Z1, Z2)])

    # The tensor still decrypts under (1, s, s^2). Relinearize before rescaling.
    products = [x * y for x, y in zip(Z1, Z2)]
    d0, d1, d2 = tensor(ct1, ct2)
    s = RPoly.from_int(secret, Q_CHAIN)
    phase = (d0 + d1 * s + d2 * s * s).to_int()
    steps["tensor"] = Step(phase, DELTA**2, products)
    relinearized = relin((d0, d1, d2), rlk, DELTA**2)
    product = rescale(relinearized)
    record("relin", relinearized, products)
    record("mul", product, products)

    # Rotate by two, then by one. The second rotation uses the first sum.
    rot2 = rotate(product, G2, gk[G2])
    t1 = product + rot2
    rot1 = rotate(t1, G1, gk[G1])
    inner = t1 + rot1
    pairs = [products[j] + products[(j + 2) % SLOTS] for j in range(SLOTS)]
    record("rotate2", rot2, products[2:] + products[:2])
    record("partial_sum", t1, pairs)
    record("rotate1", rot1, pairs[1:] + pairs[:1])
    record("inner", inner, [sum(products)] * SLOTS)

    mean = sum(products) / SLOTS
    mean_pre = pmult(inner, encode([1 / SLOTS] * SLOTS))
    mean_ct = rescale(mean_pre)
    record("mean_before_rescale", mean_pre, [mean] * SLOTS)
    record("mean", mean_ct, [mean] * SLOTS)

    # Spend the last level to make the sine approximation accurate.
    normalized = rescale(pmult(mean_ct, encode([1 / 32] * SLOTS)))
    target = [mean / 32] * SLOTS
    record("level0", normalized, target)
    raised = mod_raise(normalized).decrypt(secret)
    m = steps["level0"].phase
    overflow = [(t - x) // Q0 for t, x in zip(raised, m)]
    assert raised == [x + Q0 * i for x, i in zip(m, overflow)]

    packed, recovered = clear_bootstrap(raised, normalized.scale)
    sine = [Q0 * math.sin(math.tau * t / Q0) / math.tau for t in raised]
    steps["bootstrap"] = Step(recovered, normalized.scale, target)
    return Example(secret, p1, p2, ct1, d2, relinearized, product, steps,
                   raised, overflow, packed, sine)


if __name__ == "__main__":
    from export_toy import write_example

    example = run_example()
    for name, step in example.steps.items():
        print(f"{name:12} scale={step.scale:10.2f}  max error={step.error:.6g}",
              [round(z.real, 5) for z in step.slots])
    write_example(example, COS_DEG, DOUBLINGS)
