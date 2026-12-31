# Thermalization of Closed Quantum Systems

Symmetry-resolved exact diagonalization of the periodic 1D mixed-field Ising chain ($`N = 8`$ to $`18`$) testing the diagonal and off-diagonal eigenstate thermalization hypothesis (ETH).

[Read the 5-page paper (PDF)](paper/p43-eth-en.pdf) | [LaTeX source](paper/p43-eth-en.tex) | [Code](code/) | [Data](data/)

<p align="center">
  <img src="assets/fig1_roadmap.png" alt="Project workflow roadmap" width="98%">
</p>

## Model and ETH ansatz

We study the periodic spin-1/2 chain in dimensionless units ($`J = 1`$, $`h_x = 0.9045`$), comparing the integrable transverse-field limit ($`h_z = 0`$) against the chaotic mixed-field regime ($`h_z = 0.8090`$):

```math
H = \sum_{j=1}^{N} \bigl( J \sigma_j^z \sigma_{j+1}^z + h_x \sigma_j^x + h_z \sigma_j^z \bigr), \qquad \sigma_{N+1}^{\mu} \equiv \sigma_1^{\mu}.
```

In the resolved symmetry sectors ($`k = 0`$, $`P = +1`$, plus $`p_x = +1`$ when $`h_z = 0`$), ETH predicts that matrix elements of local operators $`\hat{O}`$ take the form

```math
O_{\alpha\beta} = O(\bar{E})\,\delta_{\alpha\beta} + e^{-S(\bar{E})/2}\, f_O(\bar{E}, \omega)\, R_{\alpha\beta}, \qquad \bar{E} = \frac{E_\alpha + E_\beta}{2}, \quad \omega = E_\alpha - E_\beta,
```

where $`R_{\alpha\beta}`$ has zero mean and unit variance off the diagonal.

## Key results

### Off-diagonal matrix anatomy (paper Fig. 4)

<p align="center">
  <img src="assets/fig4_eth_offdiag.png" alt="Off-diagonal ETH matrix anatomy at N = 16" width="98%">
</p>

**Figure 4.** Eigenbasis matrix elements of $`\sigma_1^x`$ at $`N = 16`$. The chaotic matrix is dense and banded with a smooth three-decade spectral decay beyond the integrable two-quasiparticle cutoff near $`\omega = 7.62`$. In the common low-frequency shell $`\omega \le 1.20`$, chaotic elements follow a standard Gaussian over four decades ($`\Gamma_{\mathrm{off}} = 1.61`$, near $`\pi/2 \approx 1.57`$) while integrable elements spike at zero ($`\Gamma_{\mathrm{off}} = 378.5`$).

### Diagonal eigenstate scatter (paper Fig. 2)

<p align="center">
  <img src="assets/fig2_eth_scatter.png" alt="Diagonal eigenstate scatter at N = 10 and N = 18" width="96%">
</p>

**Figure 2.** Diagonal expectation values $`\langle E_\alpha \vert \sigma_1^x \vert E_\alpha \rangle`$ at $`N = 10`$ and $`N = 18`$. Chaotic eigenstates collapse onto a smooth curve with a small $`O(1/N)`$ finite-size offset from the canonical curve, whereas integrable eigenstates remain spread across a broad band.

### Finite-size scaling and level statistics (paper Fig. 3)

<p align="center">
  <img src="assets/fig3_eth_scaling.png" alt="Finite-size ETH scaling and GOE level statistics" width="98%">
</p>

**Figure 3.** Central-window diagonal scatter tracks $`D^{-1/2}`$ scaling in the chaotic regime from $`N = 14`$ to $`18`$ while staying six times larger in the integrable sector at $`N = 18`$. The bulk spacing ratio reaches $`\langle r \rangle = 0.527 \pm 0.004`$ (GOE: $`0.531`$), compared with $`0.068`$ when symmetries are left unresolved.

### Summary of resolved sectors

| $`N`$ | $`D_{\mathrm{ch}} / D_{\mathrm{int}}`$ | $`\langle r \rangle_{\mathrm{ch}}`$ | $`\langle r \rangle_{\mathrm{int}}`$ | $`\Delta_{\mathrm{adj}}\sigma_1^x`$ (ch / int) | $`\vert \bar{\sigma}_{1,\mathrm{mc}}^x - \sigma_{1,\mathrm{can}}^x \vert_0`$ | $`\Gamma_{\mathrm{off}}`$ (ch / int) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 30 / 18 | $`0.613 \pm 0.057`$ | $`0.349 \pm 0.093`$ | 0.0844 / 0.0709 | 0.0344 | 1.48 / 6.0 |
| 10 | 78 / 44 | $`0.603 \pm 0.044`$ | $`0.279 \pm 0.071`$ | 0.0482 / 0.0892 | 0.0272 | 1.62 / 17.7 |
| 12 | 224 / 122 | $`0.537 \pm 0.021`$ | $`0.333 \pm 0.042`$ | 0.0344 / 0.0661 | 0.0362 | 1.62 / 48.9 |
| 14 | 687 / 362 | $`0.518 \pm 0.013`$ | $`0.324 \pm 0.022`$ | 0.0219 / 0.0543 | 0.0259 | 1.62 / 109 |
| 16 | 2250 / 1162 | $`0.516 \pm 0.008`$ | $`0.233 \pm 0.012`$ | 0.0134 / 0.0489 | 0.0205 | 1.64 / 569 |
| 18 | 7685 / 3914 | $`0.527 \pm 0.004`$ | $`0.266 \pm 0.007`$ | 0.0075 / 0.0440 | 0.0174 | 1.71 / 6673 |

Values match Table 1 of the paper (`off_mx` uses the narrow central 200-state energy window, distinct from the broader $`\omega \le 1.20`$ shell in Fig. 4).

## Reproduce

```bash
pip install -r code/requirements.txt
cd code
python test_ed.py
python run_ed.py --sizes 8 10 12 14 16 18 --unresolved 8 10 12 --save-offdiag-n 16 --out-dir ../data
python run_figures.py --force --data-dir ../data --out-dir ../paper/figures
```

The full $`N = 8`$ to $`18`$ sweep ran in 46 s on 8 physical CPU cores (`1.42 GB` estimated peak solver RAM at $`N = 18`$, IASBS HPC `nod03`). See [`code/README.md`](code/README.md) for module details.
