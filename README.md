# csfcount

How many spin-adapted configurations belong to a given spin state?
For the **CAS(8,8) triplet**, the answer is **2,352**. Counting all 3,136
determinants at spin projection 1 would overestimate the dimension by one third.

This repository is a **new reconstruction** of Mushtaq Ahmad Mir's
`csfcount` project from its documented behavior. The implementation and
tests were written afresh. The original source and commit history were unavailable.

## Run the example

Use Python 3.10 or later. From the repository root, the exact counter runs
with the standard library alone.

```console
$ python -m csfcount 8 8 3
2352
```

The arguments are **active electrons**, **active spatial orbitals**, and
**spin multiplicity** (2S + 1). Install with `python -m pip install .` to
use the `csfcount` command from any directory.

```python
from csfcount import count, determinants

assert determinants(8, 8, 3) == 3136
assert count(8, 8, 3) == 2352
assert count(3, 3, 2) == 8
```

## Why the two numbers differ

A fixed spin projection includes contributions from every compatible higher
spin. Each multiplet contributes one state at each allowed projection.
For the example above, subtracting the 784 states with projection 2
removes the higher-spin contributions exactly once.

| Spin multiplicity | Determinants at Mₛ = S | Spin-adapted CSFs |
| --- | ---: | ---: |
| 1 (singlet) | 4,900 | 1,764 |
| 3 (triplet) | 3,136 | 2,352 |
| 5 (quintet) | 784 | 720 |
| 7 (septet) | 64 | 63 |
| 9 (nonet) | 1 | 1 |

Weighting the CSF counts by their multiplicities recovers all 12,870
eight-electron determinants in 16 spin orbitals.

## Exact calculation

Let `m` be the number of spatial orbitals, `N` the electron count,
`a = N/2 + S` and `b = N/2 - S`. Write `C(m,k)` for a binomial
coefficient, taking it to be zero outside the range from 0 to m.
Every call to `count` compares two integer expressions.

- **Projection difference** computes `C(m,a) C(m,b) - C(m,a+1) C(m,b-1)`.
- **Weyl dimension** computes `(2S+1) C(m+1,a+1) C(m+1,b) / (m+1)`.

A disagreement raises `ArithmeticError`. Inputs must be integers with
`m >= 1`, `0 <= N <= 2m` and a positive multiplicity of opposite parity
to N. A parity-compatible spin above the physical maximum gives zero.
These counts impose no point-group symmetry restrictions.

## Independent numerical check

```console
$ python -m pip install ".[verify]"
$ csfcount 4 4 3 --verify
15
```

`spin_spectrum(4, 4)` returns `{1: 20, 3: 15, 5: 1}`. The verifier encodes
each determinant as a bitmask and applies fermionic creation and annihilation
operators with their signs. It builds and diagonalizes the full spin-squared
matrix, then divides each eigenvalue's degeneracy by the corresponding
multiplicity. This uses NumPy and is limited to 12 spatial orbitals and
600 determinants. Use the exact counter for CAS(8,8).

## Tests

```sh
python -m pip install ".[test]"
python -m pytest -q
```

The 84 cases cover reference values, numerical spectra, particle-hole
symmetry, completeness, large integers, error handling and the command line.
See the [test suite](tests/test_csfcount.py) and [CI workflow](.github/workflows/tests.yml).

## License

[MIT](LICENSE)
