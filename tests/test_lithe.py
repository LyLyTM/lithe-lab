import unittest
from fractions import Fraction as F
from itertools import product

from lithe.core import (
    atoms_coordinate,
    atoms_hadamard,
    atoms_twin,
    census_greedy,
    census_top_l,
    coefficients,
    energy,
    fixed_budget_rank,
    greedy_unit_step,
    hadamard,
    naive_bits,
    packed_bits,
    reconstruct,
    resident_slots,
    rounding_unit_step,
    serving_crossover,
    top_l_error,
)

GRID = [F(k, 2) for k in range(-2, 3)]


class TestHadamard(unittest.TestCase):
    def test_orthogonality(self):
        for n in (1, 2, 4, 8, 16):
            h = hadamard(n)
            for i in range(n):
                for k in range(n):
                    dot = sum(h[i][j] * h[k][j] for j in range(n))
                    self.assertEqual(dot, n if i == k else 0)

    def test_bad_order(self):
        with self.assertRaises(ValueError):
            hadamard(3)

    def test_reconstruction_exact(self):
        h = hadamard(8)
        v = [F(k, 8) for k in (3, -1, 0, 5, -7, 2, 1, -4)]
        self.assertEqual(reconstruct(coefficients(v, h), h), v)

    def test_parseval(self):
        h = hadamard(8)
        v = [F(k, 4) for k in (1, -3, 2, 0, 5, -1, 4, -2)]
        self.assertEqual(
            energy(v), sum(8 * c * c for c in coefficients(v, h))
        )

    def test_spike_coefficients_flat(self):
        for n in (4, 8, 16):
            v = [F(1)] + [F(0)] * (n - 1)
            self.assertEqual(coefficients(v, hadamard(n)), [F(1, n)] * n)

    def test_dense_single_coefficient(self):
        h = hadamard(8)
        v = [F(x, 2) for x in h[3]]
        c = coefficients(v, h)
        self.assertEqual(c[3], F(1, 2))
        self.assertEqual(sum(1 for x in c if x != 0), 1)


class TestTopL(unittest.TestCase):
    def test_census_values(self):
        res = census_top_l(4, GRID)
        self.assertEqual(res["count"], 625)
        self.assertEqual(res["mean_energy"], F(2))
        self.assertEqual(res["hadamard_mean_error"][1], F(173, 250))
        self.assertEqual(res["hadamard_mean_error"][2], F(7, 25))
        self.assertEqual(res["hadamard_mean_error"][4], F(0))
        # Hadamard beats coordinate on this grid at L=1,2.
        self.assertLess(
            res["hadamard_mean_error"][1], res["coordinate_mean_error"][1]
        )
        self.assertLess(
            res["hadamard_mean_error"][2], res["coordinate_mean_error"][2]
        )

    def test_spike_top_l_relative(self):
        n = 16
        v = [F(1)] + [F(0)] * (n - 1)
        for keep in (1, 4, 8):
            self.assertEqual(
                top_l_error(v, hadamard(n), keep), F(n - keep, n)
            )


class TestUnitStep(unittest.TestCase):
    def test_spike_vanishes_at_fixed_step(self):
        # Coefficient 1/8 with step 1/4: every step has zero gain.
        v = [F(1)] + [F(0)] * 7
        steps, err = greedy_unit_step(v, atoms_hadamard(8), F(1, 4))
        self.assertEqual((steps, err), (0, F(1)))

    def test_twin_rescues_spike_and_dense(self):
        n = 8
        h = hadamard(n)
        spike = [F(1)] + [F(0)] * (n - 1)
        dense = [F(x, 2) for x in h[1]]
        self.assertEqual(greedy_unit_step(spike, atoms_twin(n), F(1, 4)), (4, F(0)))
        self.assertEqual(greedy_unit_step(dense, atoms_twin(n), F(1, 4)), (2, F(0)))
        self.assertEqual(
            greedy_unit_step(dense, atoms_coordinate(n), F(1, 4)), (16, F(0))
        )

    def test_greedy_beats_rounding_on_ties(self):
        # Same census error, greedy spends fewer indices (skips ties).
        g_steps, g_err = census_greedy(4, GRID, atoms_hadamard(4), F(1, 4))
        r_steps = F(0)
        r_err = F(0)
        for v in product(GRID, repeat=4):
            s, e = rounding_unit_step(v, hadamard(4), F(1, 4))
            r_steps += s
            r_err += e
        self.assertEqual(g_err, r_err / 625)
        self.assertLess(g_steps, r_steps / 625)

    def test_twin_census_exact(self):
        steps, err = census_greedy(4, GRID, atoms_twin(4), F(1, 4))
        self.assertEqual(err, F(0))
        self.assertLess(steps, F(6))


class TestPackingResidentServing(unittest.TestCase):
    def test_power_of_two_alphabet_no_saving(self):
        for alphabet in (8, 16, 32):
            self.assertEqual(packed_bits(alphabet, 100), naive_bits(alphabet, 100))

    def test_non_power_alphabet_saves(self):
        self.assertEqual(packed_bits(24, 1000), 4585)
        self.assertEqual(naive_bits(24, 1000), 5000)
        self.assertLess(packed_bits(12, 100), naive_bits(12, 100))

    def test_resident_slots(self):
        slots, _ = resident_slots(F(80000), F(8))
        self.assertEqual(slots, 10000)
        slots, size = resident_slots(F(80000), F(323, 100), F(0), F(8))
        self.assertEqual((slots, size), (10000, F(8)))
        slots, _ = resident_slots(F(80000), F(323, 100), F(4))
        self.assertEqual(slots, 11065)

    def test_fixed_budget_rank(self):
        curve = census_top_l(4, GRID)["hadamard_mean_error"]
        alloc, mean_err = fixed_budget_rank(curve, 64, 64)
        self.assertEqual(alloc, (1, 1))
        self.assertEqual(mean_err, F(173, 250))
        alloc, mean_err = fixed_budget_rank(curve, 16, 64)
        self.assertEqual(mean_err, F(0))

    def test_serving_crossover(self):
        self.assertEqual(
            serving_crossover(F(456, 100), F(10), F(9)), F(456, 100)
        )
        self.assertIsNone(serving_crossover(F(456, 100), F(10), F(10)))
        self.assertIsNone(serving_crossover(F(456, 100), F(9), F(10)))

    def test_abstract_arithmetic(self):
        # Implied index-file size ratio r64/r16 from 47x / 190x claims.
        self.assertEqual(F(4 * 47, 190), F(94, 95))


if __name__ == "__main__":
    unittest.main()
