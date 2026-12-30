# Eigenstate Thermalization in the 1D Mixed-Field Ising Chain (SM3 Fall 2026, P43)

Symmetry-resolved exact diagonalization study of the Eigenstate Thermalization Hypothesis (ETH) in the periodic 1D mixed-field Ising chain (`J = 1.0`, `h_x = 0.9045`, comparing integrable `h_z = 0` against chaotic `h_z = 0.8090` for `N = 8` to `18`).

## Repository layout

- `code/eth_ed.py`: symmetry-resolved exact diagonalization (`(k=0, P=+1)` and `p_x=+1` at `h_z=0`), canonical thermal curves, diagonal/off-diagonal ETH metrics, level-spacing ratios `<r>`, and exact `N = 8` brute-force + Jordan-Wigner self-checks.
- `code/make_figures.py`: builds vector figures `paper/figures/fig1_eth_scatter.pdf` and `paper/figures/fig2_eth_scaling.pdf`.
- `code/requirements.txt`: Python 3.12+ dependencies (`numpy`, `scipy`, `matplotlib`).
- `data/`: `summary.json` (`N = 8..18`) and plotting datasets (`N = 10, 18`).
- `paper/`: XeLaTeX (`xepersian`) source `main.tex`, vector figures, and compiled 5-page Persian report `14041507-Sattary-P43.pdf`.

## Reproduction

```bash
pip install -r code/requirements.txt
python code/eth_ed.py --self-check
python code/eth_ed.py --sizes 8 10 12 14 --unresolved 8 10 12 --out-dir data
python code/make_figures.py --data-dir data --out-dir paper/figures
```

For the full `N = 8..18` sweep matching the paper (`N = 18` takes ~25 s and ~1.5 GB RAM on an 8-core CPU):

```bash
python code/eth_ed.py --sizes 8 10 12 14 16 18 --unresolved 8 10 12 --out-dir data
```
