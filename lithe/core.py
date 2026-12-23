"""Exact rational model of Hadamard index-stream adapter encoding.

Self-defined toy model (only the LITHE abstract was read; this does not
reproduce the authors' codebook, encoding, or experiments):

- An adapter block is a rational vector ``v`` in Q^n.
- The deterministic codebook is the Sylvester Hadamard matrix H_n
  (entries +-1, H H^T = n I).  Coefficients are ``c_i = <v, h_i> / n``
  and ``v = sum_i c_i h_i`` exactly.
- Encodings compared:
  * top-L: keep the L largest-|c_i| atoms, store (index, coefficient);
  * unit-step index stream: repeatedly add ``s * sign * h_i`` (only the
    signed index is stored, no coefficient bits), greedy by exact gain;
  * coordinate atoms and a "twin" union (Hadamard + coordinate).
- Bit packing of an index stream over an alphabet of size M, resident
  slot arithmetic, fixed index budgets across ranks, and a serving
  cost crossover model.  All arithmetic is exact (Fraction / int).
"""

from fractions import Fraction
from itertools import product
import math

F = Fraction


def hadamard(n):
    """Sylvester Hadamard matrix of order n (power of two), entries +-1."""
    if n < 1 or n & (n - 1):
        raise ValueError("n must be a power of two")
    h = [[1]]
    while len(h) < n:
        h = [row + row for row in h] + [row + [-x for x in row] for row in h]
    return h


def coefficients(v, h):
    """Exact Hadamard coefficients c_i = <v, h_i> / n."""
    n = len(v)
    return [sum(v[j] * h[i][j] for j in range(n)) / n for i in range(n)]


def reconstruct(c, h):
    n = len(c)
    return [sum(c[i] * h[i][j] for i in range(n)) for j in range(n)]


def energy(v):
    return sum(x * x for x in v)


def top_l_error(v, h, keep):
    """Squared error keeping the `keep` largest Hadamard coefficients."""
    n = len(v)
    parts = sorted((n * c * c for c in coefficients(v, h)), reverse=True)
    return sum(parts[keep:], F(0))


def top_l_error_coordinate(v, keep):
    parts = sorted((x * x for x in v), reverse=True)
    return sum(parts[keep:], F(0))


def census_top_l(n, values):
    """Mean top-L error over the full grid values^n, Hadamard vs coordinate."""
    h = hadamard(n)
    had = [F(0)] * (n + 1)
    coord = [F(0)] * (n + 1)
    exact = [0] * (n + 1)
    total_energy = F(0)
    count = 0
    for v in product(values, repeat=n):
        count += 1
        total_energy += energy(v)
        for keep in range(n + 1):
            err = top_l_error(v, h, keep)
            had[keep] += err
            coord[keep] += top_l_error_coordinate(v, keep)
            if err == 0:
                exact[keep] += 1
    return {
        "count": count,
        "mean_energy": total_energy / count,
        "hadamard_mean_error": [e / count for e in had],
        "coordinate_mean_error": [e / count for e in coord],
        "hadamard_exact_share": [F(e, count) for e in exact],
    }


def atoms_hadamard(n):
    return [[F(x) for x in row] for row in hadamard(n)]


def atoms_coordinate(n):
    return [[F(1) if j == i else F(0) for j in range(n)] for i in range(n)]


def atoms_twin(n):
    return atoms_hadamard(n) + atoms_coordinate(n)


def greedy_unit_step(v, atoms, step, max_steps=10000):
    """Greedy index stream: add step*sign*atom while exact gain > 0.

    Gain of a step along atom a is 2*step*|<res, a>| - step^2*||a||^2.
    Zero-gain (tie) steps are not taken.  Returns (steps, squared error).
    """
    res = list(v)
    steps = 0
    norms = [energy(a) for a in atoms]
    while steps < max_steps:
        best = None
        for a, na in zip(atoms, norms):
            d = sum(res[j] * a[j] for j in range(len(v)))
            gain = 2 * step * abs(d) - step * step * na
            if best is None or gain > best[0]:
                best = (gain, a, 1 if d >= 0 else -1)
        if best[0] <= 0:
            break
        _, a, sign = best
        res = [res[j] - sign * step * a[j] for j in range(len(v))]
        steps += 1
    return steps, energy(res)


def rounding_unit_step(v, h, step):
    """Round each Hadamard coefficient to a multiple of step (ties up).

    Returns (index count, squared error).  Unlike greedy, tie
    coefficients (|c| = step/2) still spend an index.
    """
    n = len(v)
    steps = 0
    err = F(0)
    for c in coefficients(v, h):
        k = math.floor(abs(c) / step + F(1, 2))
        steps += k
        err += n * (abs(c) - k * step) ** 2
    return steps, err


def census_greedy(n, values, atoms, step):
    total_steps = 0
    total_err = F(0)
    count = 0
    for v in product(values, repeat=n):
        steps, err = greedy_unit_step(list(v), atoms, step)
        total_steps += steps
        total_err += err
        count += 1
    return F(total_steps, count), total_err / count


def packed_bits(alphabet, length):
    """Bits for a stream of `length` indices over `alphabet` symbols,
    packed jointly: ceil(log2(alphabet**length))."""
    if alphabet < 2 or length < 0:
        raise ValueError("alphabet >= 2, length >= 0")
    if length == 0:
        return 0
    return (alphabet ** length - 1).bit_length()


def naive_bits(alphabet, length):
    return length * math.ceil(math.log2(alphabet))


def resident_slots(budget_mb, payload_mb, header_mb=F(0), alignment_mb=None):
    """Whole adapters that fit in a memory budget."""
    size = payload_mb + header_mb
    if alignment_mb is not None:
        size = (size // alignment_mb + 1) * alignment_mb
    return int(budget_mb // size), size


def fixed_budget_rank(mean_row_error, rows, budget):
    """Allocate a fixed total index budget across identical rows.

    mean_row_error[L] is the mean squared error of one row keeping L
    atoms.  Greedy marginal allocation; returns (allocation range,
    mean row error).  Rows are identical in expectation, so this is
    the even-spread optimum for a concave error curve.
    """
    alloc = [0] * rows
    cap = len(mean_row_error) - 1
    for _ in range(budget):
        best_i, best_gain = None, F(0)
        for i in range(rows):
            if alloc[i] < cap:
                gain = mean_row_error[alloc[i]] - mean_row_error[alloc[i] + 1]
                if gain > best_gain:
                    best_i, best_gain = i, gain
        if best_i is None:
            break
        alloc[best_i] += 1
    mean_err = sum(mean_row_error[a] for a in alloc) / rows
    return (min(alloc), max(alloc)), mean_err


def serving_crossover(decode_ms, index_per_image_ms, compiled_per_image_ms):
    """Reuse count above which decode-once compiled mode wins.

    Compiled cost for k images sharing one adapter:
    decode + k*compiled; index-resident: k*index.  Returns the exact
    threshold k* (compiled wins for k > k*), or None if compiled
    per-image cost is not lower.
    """
    gap = index_per_image_ms - compiled_per_image_ms
    if gap <= 0:
        return None
    return decode_ms / gap
