# P43: Thermalization of Closed Quantum Systems (1D Mixed-Field Ising Chain)

Symmetry-resolved exact diagonalization of the periodic 1D mixed-field Ising chain (`N = 8` to `18`) for diagonal and off-diagonal ETH tests.

Model: `J = 1.0`, `h_x = 0.9045`, integrable `h_z = 0` and chaotic `h_z = 0.8090`, periodic boundaries.

## Layout

- `eth/symmetry.py`: trivial-irrep (`k=0`, `P=+1`[, `p_x=+1`]) sector reduction and operator assembly.
- `eth/diagnostics.py`: spacing ratios, canonical curves, and diagonal/off-diagonal ETH metrics.
- `eth/plotting.py`: vector figure builders for the three data figures.
- `run_ed.py` / `run_figures.py`: CLI entry points for ED sweeps and figure generation.
- `test_ed.py`: checks against Kronecker ED, Jordan-Wigner, and RMT surmises.

## Reproduce

Requires Python 3.12+; dependencies are in `requirements.txt`.

```bash
pip install -r requirements.txt
python test_ed.py
python run_ed.py --sizes 8 10 12 14 16 18 --unresolved 8 10 12 --save-offdiag-n 16 --out-dir ../data
python run_figures.py --force --data-dir ../data --out-dir ../paper/figures
```

Run from `code/` in the repository layout (`../data`, `../paper/figures`); `N = 18` needs about 1.5 GB RAM.
