"""Independent arithmetic checks for the notes. Run with make test."""
import math
import random
import unittest

import ckks as ck
from toy_ckks import Q0, clear_bootstrap, difference, max_error, mod_raise, run_example


class ArithmeticTests(unittest.TestCase):
    def test_four_point_figure(self):
        # Figure 6 uses N=4, independent of the main N=8 example.
        roots = [2, 8, 15, 9]

        def evaluate(coeffs):
            return [sum(c * x**k for k, c in enumerate(coeffs)) % 17 for x in roots]

        a, b = [3, 1, 4, 2], [2, 5, 0, 1]
        self.assertEqual(evaluate(a), [3, 16, 1, 9])
        self.assertEqual(evaluate(b), [3, 10, 1, 11])
        self.assertEqual(evaluate(ck.pmul(a, b)), [9, 7, 1, 14])
        self.assertEqual([x % 17 for x in ck.pmul(a, b)], [12, 13, 11, 10])

    def test_negacyclic_ntt(self):
        a = [3, 1, 4, 2, -1, 0, 0, 5]
        b = [2, 5, 0, 1, 0, 0, 0, -7]
        for q in ck.BASIS_PQ:
            with self.subTest(q=q):
                self.assertTrue(all(q % i for i in range(2, math.isqrt(q) + 1)))
                self.assertEqual(q % ck.TWO_N, 1)
                values = ck.ntt(a, q)
                self.assertEqual(ck.ntt_ct(a, q), [values[ck.bitrev(i)] for i in range(ck.N)])
                products = [x * y % q for x, y in zip(values, ck.ntt(b, q))]
                self.assertEqual(ck.intt(products, q), [x % q for x in ck.pmul(a, b)])
                for g in (5, 9, -1):
                    self.assertEqual([values[i] for i in ck.auto_perm(g)],
                                     ck.ntt(ck.automorphism_coeff(a, g), q))

    def test_basis_conversion(self):
        src, dst = [3, 5, 7], [11, 13]
        # Exhaust one CRT period. The two destination rows must use the same lift.
        rows = [[x % q for x in range(105)] for q in src]
        result = ck.bconv(rows, src, dst)
        self.assertEqual([r[23] for r in result], [7, 11])
        for x, pair in enumerate(zip(*result)):
            self.assertIn(pair, [tuple((x + u * 105) % p for p in dst) for u in range(3)])
        self.assertEqual(ck.bconv([[0, 16]], [17], [5]), [[0, 1]])

    def test_switch_at_every_level(self):
        rng = random.Random(12)
        s = ck.ternary(rng)
        old = ck.pmul(s, s)
        evk = ck.make_evk(rng, s, old)
        for size in range(1, len(ck.Q_CHAIN) + 1):
            basis = ck.Q_CHAIN[:size]
            modulus = math.prod(basis)
            coeffs = [rng.randrange(modulus) for _ in range(ck.N)]
            d = ck.RPoly.from_int(coeffs, basis)
            digits = list(ck.mod_up(d))
            self.assertEqual(len(digits), math.ceil(size / ck.ALPHA))
            for src, expanded in zip(ck.DIGITS, digits):
                active = [q for q in src if q in basis]
                self.assertEqual(expanded.restrict(active), d.restrict(active))
                bound = len(active) * math.prod(active)
                self.assertTrue(all(0 <= x < bound for x in expanded.to_int()))
            k0, k1 = ck.key_switch(d, evk)
            phase = ck.Ct(k0, k1, 1).decrypt(s)
            err = [ck.center(x, modulus) for x in difference(phase, ck.pmul(coeffs, old))]
            # Appendix D, with ternary key errors and D_j <= P.
            bound = ck.N * size + len(ck.P_SPECIAL) * (1 + sum(map(abs, s)))
            self.assertLess(max(map(abs, err)), bound)

    def test_rescale_rounds_signed_coefficients(self):
        for size in range(2, len(ck.Q_CHAIN) + 1):
            basis = ck.Q_CHAIN[:size]
            q = basis[-1]
            half = q // 2
            values = [0, half, half + 1, -half, -half - 1, q, -q, math.prod(basis) // 2]
            before = ck.RPoly.from_int(values, basis)
            result = ck.rescale_poly(before)
            want = [ck.center((x + half) // q, math.prod(basis[:-1])) for x in values]
            self.assertEqual(result.to_int(), want)

    def test_level_and_scale_guards(self):
        zero = ck.RPoly.from_int([0] * ck.N, [Q0])
        ct = ck.Ct(zero, zero, 10)
        with self.assertRaises(ValueError):
            ck.rescale(ct)
        with self.assertRaises(ValueError):
            ct + ck.Ct(zero, zero, 11)
        with self.assertRaises(ValueError):
            ct + mod_raise(ct)

    def test_complex_slots(self):
        slots = [1 + 2j, 3 - 1j, -0.5j, -2]
        p = ck.encode(slots)
        rotated = ck.decode(ck.automorphism_coeff(p, 5), ck.DELTA)
        self.assertLessEqual(max_error(rotated, slots[1:] + slots[:1]), ck.N / (2 * ck.DELTA))

    def test_running_example(self):
        ex = run_example()
        steps = ex.steps
        self.assertEqual(steps["tensor"].phase, ck.pmul(steps["z1"].phase, steps["z2"].phase))
        self.assertEqual(difference(steps["relin"].phase, steps["tensor"].phase),
                         [2, 2, 5, 3, -2, 4, 7, -2])
        self.assertLess(max_error(steps["inner"].slots, [70] * 4), 0.15)
        self.assertLess(max_error(steps["mean"].slots, [17.5] * 4), 0.04)
        self.assertEqual(steps["level0"].phase, [528, 0, -1, 1, 1, 0, 1, -1])
        for step in steps.values():
            ideal = ck.encode_real(step.target, step.scale)
            bound = sum(map(abs, difference(step.phase, ideal))) / step.scale
            self.assertLessEqual(step.error, bound + 1e-12)

    def test_clear_bootstrap(self):
        ex = run_example()
        before, after = ex.steps["level0"], ex.steps["bootstrap"]
        self.assertEqual(ex.overflow, [0, -1, -1, 0, 1, 0, -1, 0])
        for j, w in enumerate(ex.packed):
            self.assertAlmostEqual(w * Q0, complex(ex.raised[j], ex.raised[j + ck.SLOTS]))
        self.assertAlmostEqual(max_error(after.slots, before.slots), 0.00025602, places=8)
        self.assertAlmostEqual(max_error(after.phase, ex.sine), 0.022839, places=6)
        # A zero overflow still leaves the sine's cubic approximation error.
        _, recovered = clear_bootstrap(before.phase, before.scale)
        self.assertAlmostEqual(recovered[0], 527.77453, places=5)


if __name__ == "__main__":
    unittest.main()
