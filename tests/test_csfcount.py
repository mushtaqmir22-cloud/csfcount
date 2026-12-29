"""Reference counts, spin identities, independent spectra and CLI behavior."""

import subprocess
import sys
from math import comb

import pytest

import csfcount as cs


@pytest.mark.parametrize("n,m,mult,dets,csfs", [
    (0, 1, 1, 1, 1), (1, 1, 2, 1, 1), (2, 1, 1, 1, 1),
    (2, 2, 1, 4, 3), (2, 2, 3, 1, 1),
    (2, 3, 1, 9, 6), (2, 3, 3, 3, 3), (2, 3, 5, 0, 0),
    (3, 3, 2, 9, 8), (3, 3, 4, 1, 1),
    (4, 4, 1, 36, 20), (4, 4, 3, 16, 15), (4, 4, 5, 1, 1),
    (6, 4, 5, 0, 0),
    (8, 8, 1, 4900, 1764), (8, 8, 3, 3136, 2352),
    (8, 8, 5, 784, 720), (8, 8, 7, 64, 63), (8, 8, 9, 1, 1),
])
def test_reference_counts(n, m, mult, dets, csfs):
    assert cs.determinants(n, m, mult) == dets
    assert cs.count(n, m, mult) == csfs


@pytest.mark.parametrize("n,m,expected", [
    (0, 2, {1: 1}), (4, 2, {1: 1}), (1, 3, {2: 3}),
    (2, 2, {1: 3, 3: 1}), (3, 3, {2: 8, 4: 1}),
    (2, 4, {1: 10, 3: 6}), (6, 4, {1: 10, 3: 6}),
    (4, 4, {1: 20, 3: 15, 5: 1}), (3, 6, {2: 70, 4: 20}),
    (5, 5, {2: 75, 4: 24, 6: 1}),
])
def test_spin_squared_spectrum(n, m, expected):
    assert cs.spin_spectrum(n, m) == expected
    assert {k: cs.count(n, m, k) for k in expected} == expected


@pytest.mark.parametrize("n,m", [
    (0, 4), (1, 7), (2, 5), (3, 5), (4, 6), (7, 9), (10, 14), (21, 32),
])
def test_particle_hole_symmetry(n, m):
    for k in range(1 + n % 2, n + 2, 2):
        assert cs.count(n, m, k) == cs.count(2 * m - n, m, k)


@pytest.mark.parametrize("n,m", [
    (0, 1), (2, 2), (3, 4), (4, 3), (5, 6), (7, 7),
    (8, 8), (9, 6), (12, 8), (16, 8), (22, 30), (51, 52),
])
def test_multiplets_span_full_determinant_space(n, m):
    spins = range(1 + n % 2, min(n, 2 * m - n) + 2, 2)
    assert sum(k * cs.count(n, m, k) for k in spins) == comb(2 * m, n)


@pytest.mark.parametrize("func", [cs.count, cs.determinants])
@pytest.mark.parametrize("args,error", [
    ((2.0, 2, 1), TypeError), ((2, "2", 1), TypeError),
    ((2, 2, 1.0), TypeError), ((True, 2, 2), TypeError),
    ((2, True, 1), TypeError), ((2, 2, True), TypeError),
    ((0, 0, 1), ValueError), ((-1, 2, 2), ValueError),
    ((5, 2, 2), ValueError), ((1, 2, 0), ValueError),
    ((1, 2, 1), ValueError), ((2, 2, 2), ValueError),
])
def test_invalid_input(func, args, error):
    with pytest.raises(error):
        func(*args)


@pytest.mark.parametrize("n,m", [(6, 6), (1, 13)])
def test_spectrum_limits(n, m):
    with pytest.raises(ValueError):
        cs.spin_spectrum(n, m)


def test_formula_disagreement_is_detected(monkeypatch):
    monkeypatch.setattr(cs, "_weyl", lambda m, a, b: 4)
    with pytest.raises(ArithmeticError):
        cs.count(2, 2)


def test_large_singlet_by_occupation_and_catalan_numbers():
    # Choose 2r singly occupied orbitals, pair the rest, then couple to S=0.
    expected = sum(
        comb(100, 2*r) * comb(100 - 2*r, 50 - r) * (comb(2*r, r) // (r + 1))
        for r in range(51)
    )
    result = cs.count(100, 100)
    assert type(result) is int and result == expected


def run_cli(args):
    return subprocess.run(
        [sys.executable, "-m", "csfcount", *args.split()],
        text=True, capture_output=True, timeout=30,
    )


@pytest.mark.parametrize("args,expected", [
    ("8 8 3", 2352), ("2 2 1 --verify", 3),
    ("3 3 4 --verify", 1), ("2 3 5", 0),
])
def test_cli_count(args, expected):
    result = run_cli(args)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.parametrize("args", ["2 2 2", "two 2 1", "8 8 3 --verify"])
def test_cli_invalid_input(args):
    result = run_cli(args)
    assert result.returncode == 2
    assert result.stderr and "Traceback" not in result.stderr
