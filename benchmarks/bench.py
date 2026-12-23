"""Benchmark tables for lithe-lab.  Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F
from itertools import product
import random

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
    resident_slots,
    rounding_unit_step,
    serving_crossover,
)

GRID = [F(k, 2) for k in range(-2, 3)]  # -1, -1/2, 0, 1/2, 1


def pct(x):
    return f"{float(x) * 100:.2f}%"


def table1_atoms():
    print("== 1. Spike vs dense vs mix: unit-step index stream (step 1/4) ==")
    for n in (4, 8, 16):
        h = hadamard(n)
        targets = {
            "spike e1": [F(1)] + [F(0)] * (n - 1),
            "dense h1/2": [F(x, 2) for x in h[1]],
            "mix e1/2+h1/4": [
                (F(1, 2) if j == 0 else F(0)) + F(h[1][j], 4) for j in range(n)
            ],
        }
        for name, v in targets.items():
            row = []
            for label, atoms in (
                ("had", atoms_hadamard(n)),
                ("coord", atoms_coordinate(n)),
                ("twin", atoms_twin(n)),
            ):
                steps, err = greedy_unit_step(v, atoms, F(1, 4))
                row.append(f"{label}: {steps} idx err={err}")
            print(f"n={n:2d} {name:16s} " + " | ".join(row))


def table2_census_top_l():
    print("\n== 2. Census n=4 grid {-1,-1/2,0,1/2,1}^4 (625 targets): top-L ==")
    res = census_top_l(4, GRID)
    print(f"mean energy {res['mean_energy']}")
    for keep in range(5):
        had = res["hadamard_mean_error"][keep]
        coord = res["coordinate_mean_error"][keep]
        print(
            f"L={keep}: hadamard mean err {had} ({pct(had / res['mean_energy'])} of energy), "
            f"coordinate {coord} ({pct(coord / res['mean_energy'])}), "
            f"hadamard exact {pct(res['hadamard_exact_share'][keep])}"
        )
    # Random sign codebook vs Hadamard, top-1 over all sign targets n=8.
    rng = random.Random(7)
    n = 8
    rand_atoms = [[rng.choice([-1, 1]) for _ in range(n)] for _ in range(n)]
    coherence = max(
        abs(sum(rand_atoms[i][j] * rand_atoms[k][j] for j in range(n))) / n
        for i in range(n)
        for k in range(i + 1, n)
    )
    for label, atoms in (("hadamard", hadamard(n)), ("random(seed 7)", rand_atoms)):
        total = F(0)
        count = 0
        for v in product([F(-1, 2), F(1, 2)], repeat=n):
            best = max(
                sum(v[j] * a[j] for j in range(n)) ** 2 / n for a in atoms
            )
            total += energy(v) - best
            count += 1
        print(
            f"top-1 sign targets n=8 {label}: mean err {total / count} "
            f"({pct(total / count / 2)} of energy)"
        )
    print(f"random codebook coherence {coherence} (hadamard: 0)")


def table3_unit_step():
    print("\n== 3. Unit-step stream census n=4: greedy vs coefficient rounding ==")
    h = hadamard(4)
    for step in (F(1, 2), F(1, 4), F(1, 8)):
        g_steps, g_err = census_greedy(4, GRID, atoms_hadamard(4), step)
        r_steps = F(0)
        r_err = F(0)
        count = 0
        for v in product(GRID, repeat=4):
            s, e = rounding_unit_step(v, h, step)
            r_steps += s
            r_err += e
            count += 1
        print(
            f"step={step}: greedy mean {float(g_steps):.3f} idx err {float(g_err):.4f} | "
            f"rounding mean {float(r_steps / count):.3f} idx err {float(r_err / count):.4f}"
        )


def table4_twin():
    print("\n== 4. Twin codebook census n=4, step 1/4 ==")
    for label, atoms in (
        ("hadamard", atoms_hadamard(4)),
        ("coordinate", atoms_coordinate(4)),
        ("twin", atoms_twin(4)),
    ):
        steps, err = census_greedy(4, GRID, atoms, F(1, 4))
        print(f"{label:10s} mean {float(steps):.3f} idx, mean err {float(err):.4f}")


def table5_packing():
    print("\n== 5. Bit packing an index stream: packed vs per-index ceil ==")
    for alphabet in (8, 12, 16, 24, 48, 96):
        for length in (100, 1000):
            packed = packed_bits(alphabet, length)
            naive = naive_bits(alphabet, length)
            print(
                f"alphabet={alphabet:3d} L={length:4d}: packed {packed} "
                f"naive {naive} saved {naive - packed} "
                f"({(naive - packed) / naive:.1%})"
            )


def table6_scale():
    print("\n== 6. Scale mismatch: targets t*v, fixed step 1/4, hadamard n=4 ==")
    base = list(product(GRID, repeat=4))
    for t in (F(1, 4), F(1, 2), F(1), F(2), F(4)):
        steps = 0
        err = F(0)
        total_energy = F(0)
        for v in base:
            tv = [t * x for x in v]
            s, e = greedy_unit_step(tv, atoms_hadamard(4), F(1, 4))
            steps += s
            err += e
            total_energy += energy(tv)
        print(
            f"t={t}: mean {steps / len(base):.2f} idx, "
            f"relative err {pct(err / total_energy)}"
        )


def table7_rank():
    print("\n== 7. Fixed total index budget across ranks (mean row curve, n=4) ==")
    curve = census_top_l(4, GRID)["hadamard_mean_error"]
    for rows in (4, 16, 64):
        for budget in (16, 64, 256):
            alloc, mean_err = fixed_budget_rank(curve, rows, budget)
            print(
                f"rows={rows:2d} budget={budget:3d}: per-row L {alloc[0]}-{alloc[1]}, "
                f"mean row err {float(mean_err):.4f} ({pct(mean_err / 2)} of mean energy)"
            )
    print(
        "abstract arithmetic: dense files 47x (r=16) and 190x (r=64) the index "
        f"file, dense size ~4x from r=16 to r=64, implies index file ratio "
        f"r64/r16 = 4*47/190 = {F(4 * 47, 190)} = {float(F(4 * 47, 190)):.3f}"
    )


def table8_resident_serving():
    print("\n== 8. Resident slots (80,000 MB budget) and serving crossover ==")
    for payload in (F(323, 100), F(8)):
        for header in (F(0), F(1, 10), F(1), F(4)):
            slots, size = resident_slots(F(80000), payload, header)
            print(
                f"payload {float(payload):.2f} MB + header {float(header):.1f} MB "
                f"-> {slots} slots"
            )
    for alignment in (F(1), F(2), F(8), F(16)):
        slots, size = resident_slots(F(80000), F(323, 100), F(0), alignment)
        print(
            f"payload 3.23 MB aligned to {alignment} MB -> effective "
            f"{float(size):.2f} MB, {slots} slots"
        )
    print(
        "10,000 slots in 80 GB implies <= 8 MB resident per slot; "
        "10,000 x 3.23 MB on disk = 32.3 GB"
    )
    for gap in (F(1, 100), F(1, 10), F(1), F(5)):
        threshold = serving_crossover(F(456, 100), F(10), F(10) - gap)
        print(
            f"compiled saves {float(gap)} ms/image vs index-resident, "
            f"decode 4.56 ms once: compiled wins when reuse k > {float(threshold)}"
        )


if __name__ == "__main__":
    table1_atoms()
    table2_census_top_l()
    table3_unit_step()
    table4_twin()
    table5_packing()
    table6_scale()
    table7_rank()
    table8_resident_serving()
