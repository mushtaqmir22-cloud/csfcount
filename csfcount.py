"""Count spin-adapted configuration state functions in a complete active space."""

import argparse
from itertools import combinations
from math import comb


def _space(electrons, orbitals):
    if type(electrons) is not int or type(orbitals) is not int:
        raise TypeError("electrons and orbitals must be integers")
    if orbitals < 1 or not 0 <= electrons <= 2 * orbitals:
        raise ValueError("require orbitals >= 1 and 0 <= electrons <= 2 * orbitals")


def _occupations(n, m, multiplicity):
    _space(n, m)
    if type(multiplicity) is not int:
        raise TypeError("multiplicity must be an integer")
    twice_s = multiplicity - 1
    if twice_s < 0 or (n - twice_s) % 2:
        raise ValueError("multiplicity must be positive and opposite in parity to N")
    return (n + twice_s) // 2, (n - twice_s) // 2


def _choose(m, k):
    return comb(m, k) if 0 <= k <= m else 0


def _projection(m, a, b):
    """Subtract the next spin-projection dimension from the current one."""
    return _choose(m, a) * _choose(m, b) - _choose(m, a + 1) * _choose(m, b - 1)


def _weyl(m, a, b):
    """Two-column Weyl dimension formula, evaluated entirely in integers."""
    numerator = (a - b + 1) * _choose(m + 1, a + 1) * _choose(m + 1, b)
    value, remainder = divmod(numerator, m + 1)
    if remainder:
        raise ArithmeticError("non-integral Weyl dimension")
    return value


def count(electrons, orbitals, multiplicity=1):
    """Return the number of spin-S multiplets, where multiplicity = 2S + 1."""
    a, b = _occupations(electrons, orbitals, multiplicity)
    result = _projection(orbitals, a, b)
    if result != _weyl(orbitals, a, b):
        raise ArithmeticError("the two CSF formulas disagree")
    return result


def determinants(electrons, orbitals, multiplicity=1):
    """Return the determinant dimension of the M_S = S subspace."""
    a, b = _occupations(electrons, orbitals, multiplicity)
    return _choose(orbitals, a) * _choose(orbitals, b)


def _flip(state, source, target):
    """Apply creation(target) after annihilation(source) in orbital order."""
    if not state & (1 << source) or state & (1 << target):
        return None
    crossings = (state & ((1 << source) - 1)).bit_count()
    reduced = state ^ (1 << source)
    crossings += (reduced & ((1 << target) - 1)).bit_count()
    return reduced | (1 << target), (-1) ** crossings


def spin_spectrum(electrons, orbitals):
    """Numerically count all multiplets from the full N-electron S² matrix.

    Requires NumPy. To bound memory and time, use at most 12 orbitals
    and 600 determinants. No counting formula enters this calculation.
    """
    _space(electrons, orbitals)
    if orbitals > 12 or comb(2 * orbitals, electrons) > 600:
        raise ValueError("spin verification supports at most 12 orbitals and 600 determinants")
    import numpy as np

    # All alpha orbitals precede all beta orbitals in each determinant.
    m = orbitals
    states = [sum(1 << k for k in occ) for occ in combinations(range(2 * m), electrons)]
    index = {mask: i for i, mask in enumerate(states)}
    raising = np.zeros((len(states), len(states)))
    ms = np.empty(len(states))
    for j, mask in enumerate(states):
        ms[j] = (mask & ((1 << m) - 1)).bit_count() - electrons / 2
        for p in range(m):
            term = _flip(mask, p + m, p)
            if term is not None:
                new_mask, sign = term
                raising[index[new_mask], j] = sign

    # S² = S₋ S₊ + Sz(Sz + 1), with hbar = 1.
    squared = raising.T @ raising + np.diag(ms * (ms + 1))
    eigenvalues = np.linalg.eigvalsh(squared)
    spectrum = {}
    for twice_s in range(electrons % 2, min(electrons, 2 * m - electrons) + 1, 2):
        spin = twice_s / 2
        degeneracy = int(np.count_nonzero(abs(eigenvalues - spin * (spin + 1)) < 1e-8))
        copies, remainder = divmod(degeneracy, twice_s + 1)
        if remainder or not copies:
            raise ArithmeticError("invalid spin degeneracy")
        spectrum[twice_s + 1] = copies
    if sum(k * v for k, v in spectrum.items()) != len(states):
        raise ArithmeticError("unclassified spin eigenvalues")
    return spectrum


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("electrons", type=int, help="active electrons N")
    parser.add_argument("orbitals", type=int, help="active spatial orbitals M")
    parser.add_argument("multiplicity", type=int, help="spin multiplicity 2S + 1")
    parser.add_argument("--verify", action="store_true", help="diagonalize S² (small spaces)")
    args = parser.parse_args(argv)
    try:
        answer = count(args.electrons, args.orbitals, args.multiplicity)
        if args.verify:
            spectrum = spin_spectrum(args.electrons, args.orbitals)
            if answer != spectrum.get(args.multiplicity, 0):
                raise ArithmeticError("spin diagonalization disagrees with the formulas")
    except ValueError as error:
        parser.error(str(error))
    except ImportError:
        parser.error("install NumPy to use --verify")
    print(answer)


if __name__ == "__main__":
    main()
