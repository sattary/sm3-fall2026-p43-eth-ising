# Thermalization of Closed Quantum Systems (P43)

Symmetry-resolved exact diagonalization of the periodic 1D mixed-field Ising chain (`J = 1.0`, `h_x = 0.9045`, integrable `h_z = 0` vs chaotic `h_z = 0.8090`, `N = 8` to `18`) testing the Eigenstate Thermalization Hypothesis (ETH).

## Contents

- `paper/p43-eth-en.pdf` (`p43-eth-en.tex`): 5-page English report (`10pt`, LuaLaTeX).
- `paper/14041507-Sattary-P43.pdf` (`main.tex`): 5-page Persian submission (`10pt`, XeLaTeX).
- `paper/figures/`: TikZ workflow schematic and three vector data figures.
- `code/`: modular Python ED package (`eth/`), CLI runners (`run_ed.py`, `run_figures.py`), and checks (`test_ed.py`).
- `data/`: `summary.json` (`N = 8..18`), diagonal datasets (`N = 10, 18`), and `N = 16` off-diagonal data (`N16_offdiag.npz`).

## Quick start

```bash
pip install -r code/requirements.txt
cd code
python test_ed.py
python run_ed.py --sizes 8 10 12 14 16 18 --unresolved 8 10 12 --save-offdiag-n 16 --out-dir ../data
python run_figures.py --force --data-dir ../data --out-dir ../paper/figures
```

The full `N = 8..18` sweep takes 46 s on 8 CPU cores (~1.4 GB peak RAM at `N = 18`).
