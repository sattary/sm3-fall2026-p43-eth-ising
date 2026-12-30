# Eigenstate Thermalization in the 1D Mixed-Field Ising Chain (SM3 Fall 2026, P43)

Symmetry-resolved exact diagonalization study of the Eigenstate Thermalization Hypothesis (ETH) in the periodic 1D mixed-field Ising chain (`J = 1.0`, `h_x = 0.9045`, comparing integrable `h_z = 0` against chaotic `h_z = 0.8090` for `N = 8` to `18`).

## Repository layout

- `code/eth/symmetry.py`: bit-reversal LUT, vectorized trivial-irrep orbit reduction `(k=0, P=+1[, p_x=+1])`, dense Hamiltonian and sparse `M_x` assembly, and small-`N` unresolved full-space builder.
- `code/eth/diagnostics.py`: bulk level-spacing ratios `<r>`, Atas et al. (2013) GOE and Poisson surmises, canonical thermal curves, diagonal ETH window metrics, and full-bandwidth off-diagonal matrix-element diagnostics.
- `code/eth/plotting.py`: publication vector figure builders (`fig1_eth_scatter.pdf`, 3-panel `fig2_eth_scaling.pdf`, and 3-panel off-diagonal ETH anatomy `fig3_eth_offdiag.pdf`).
- `code/run_ed.py`, `code/run_figures.py`, `code/test_ed.py`: thin CLI orchestrators and standalone verification suite (`N = 8` brute-force Kronecker check, exact Jordan-Wigner ground-state energy, off-diagonal pair symmetry check, and RMT surmise normalization).
- `data/`: `summary.json` (`N = 8..18`), diagonal datasets (`N = 10, 18`), and full-bandwidth `N = 16` off-diagonal matrix data (`N16_offdiag.npz`).
- `paper/`:
  - English paper: `p43-eth-en.tex` and `p43-eth-en.pdf` (`10pt`, LuaLaTeX + `MLModern`, 5 pages).
  - Persian paper: `main.tex` and `14041507-Sattary-P43.pdf` (`10pt`, XeLaTeX + `xepersian`, 5 pages).
  - Vector figures: `figures/fig1_roadmap.tex` / `.pdf` (TikZ workflow), `figures/fig1_eth_scatter.pdf`, `figures/fig2_eth_scaling.pdf`, `figures/fig3_eth_offdiag.pdf`.

## Reproduction

```bash
pip install -r code/requirements.txt
cd code
python test_ed.py
python run_ed.py --sizes 8 10 12 14 --unresolved 8 10 12 --out-dir ../data
python run_ed.py --only-offdiag 16 --out-dir ../data
python run_figures.py --force --data-dir ../data --out-dir ../paper/figures
```

For the full `N = 8..18` sweep matching the paper (`N = 18` takes ~25 s and ~1.5 GB RAM on an 8-core CPU):

```bash
python run_ed.py --sizes 8 10 12 14 16 18 --unresolved 8 10 12 --save-offdiag-n 16 --out-dir ../data
```
