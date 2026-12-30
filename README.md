# Thermalization of Closed Quantum Systems

Symmetry-resolved exact diagonalization of the periodic 1D mixed-field Ising chain (`N = 8` to `18`, integrable `h_z = 0` vs chaotic `h_z = 0.8090`, `h_x = 0.9045`, `J = 1`) testing diagonal and off-diagonal Eigenstate Thermalization Hypothesis (ETH).

**[Read the 5-page paper (PDF)](paper/p43-eth-en.pdf)**

![Workflow roadmap](assets/fig1_roadmap.png)

### Key results

![Off-diagonal ETH matrix anatomy at N=16](assets/fig4_eth_offdiag.png)
*Split-triangle eigenbasis matrix of $\sigma_1^x$ at $N=16$, three-decade chaotic spectral decay beyond the integrable two-quasiparticle cutoff ($7.62$), and four-decade Gaussian collapse ($\Gamma_{\mathrm{off}} = 1.61$ vs $378$).*

![Diagonal eigenstate scatter at N=10 and N=18](assets/fig2_eth_scatter.png)
*Diagonal expectation values $\langle E_\alpha|\sigma_1^x|E_\alpha\rangle$ collapsing onto the thermal curve in the chaotic regime while staying broad in the integrable GGE regime.*

![Finite-size ETH scaling and GOE level statistics](assets/fig3_eth_scaling.png)
*Exponential $D^{-1/2}$ diagonal decay, convergence to GOE ($\langle r\rangle = 0.527$ at $N=18$), and bulk spacing density $P(r)$.*

### Reproduce

```bash
pip install -r code/requirements.txt
cd code
python test_ed.py
python run_ed.py --sizes 8 10 12 14 16 18 --unresolved 8 10 12 --save-offdiag-n 16 --out-dir ../data
python run_figures.py --force --data-dir ../data --out-dir ../paper/figures
```

Full `N = 8..18` sweep runs in 46 s on 8 CPU cores (~1.4 GB peak RAM at `N = 18`). Source files: `paper/p43-eth-en.tex`, `code/eth/`, and `data/`.
