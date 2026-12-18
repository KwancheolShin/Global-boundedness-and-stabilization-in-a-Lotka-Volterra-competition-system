# Numerical experiments and figures

**Global boundedness, finite-time blow-up and stabilization in a Lotka–Volterra system with density-suppressed motility and nonlocal interactions**

K. Kavitha, R. Kumar Dubey, Gurusamy Arumugam and Kwancheol Shin

[Download version 2.0.1 (ZIP)](https://github.com/KwancheolShin/Global-boundedness-and-stabilization-in-a-Lotka-Volterra-competition-system/archive/refs/tags/v2.0.1.zip) · [Saved data](data/) · [Figure PDFs](figures/) · [Simulation code](scripts/)

## Find a result

| Manuscript | Calculation | Saved output | Run from the repository root |
| --- | --- | --- | --- |
| A · [Figure 1(a)](figures/1_convergence.pdf) | Linear uptake on the interval | [Errors and fitted rate](data/A_interval.json) | `python scripts/sim.py` |
| A · [Figure 1(b)](figures/1_convergence.pdf) | Linear uptake on the square | [Errors](data/A_square.json) | `python scripts/A_square.py` |
| A · Mesh refinement | Grid differences at t = 0.1 | [1D and 2D comparisons](data/spatial_order.json) | `python scripts/A_mesh.py` |
| A · [Figure 2](figures/2_hollingII.pdf) | Holling type II uptake | [Errors and profiles](data/A_hollingII.json) | `python scripts/A_hollingII.py` |
| B · [Figure 3](figures/3_exclusion.pdf) | Exclusion at negative and zero invasion rates | [Errors and mass](data/B_exclusion.json) | `python scripts/B_exclusion.py` |
| C · [Figure 4(a,b)](figures/4_critical.pdf) | Linear uptake on either side of the critical curve | [Trajectories and crossing times](data/C_linear.json) | `python scripts/C_linear.py` |
| C · [Figure 4(c)](figures/4_critical.pdf) | Holling types II and III at the critical point | [Time series](data/series.csv), [fits](data/summary.json), [mesh and tolerance checks](data/checks.csv) | `python scripts/run_critical.py` |
| C · Independent check | Type III solution with Radau and Jacobian checks | [Comparison](data/radau.json) | `python scripts/verify_critical.py` |

## Check the reported values

Extract the ZIP and run the following from its top-level folder. This step uses only the Python standard library (3.10 or later). It checks the stored results without running the solvers.

```sh
python check_numbers.py
```

The script fits the interval error envelope in A, checks grid differences, and fits the two exclusion slopes in B. In C it checks the crossing times, the consumer means at t = 100,000, the two type III slopes over the final decade and the 200/400-cell comparison.

## Regenerate Figures 1–4

The calculations were tested on Windows with Python 3.14.6. The [requirements](requirements.txt) pin NumPy, SciPy and Matplotlib. In a fresh Python environment, run

```sh
python -m pip install -r requirements.txt
python plot_figures.py
```

The four PDFs appear in `reproduced/`. The archived PDFs in `figures/` stay unchanged. Different font libraries and package versions can affect rendering.

## Repeat the simulations

Run the commands in the table. Each writes to `recomputed/`, leaving `data/` untouched. For comparable timings, set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 before starting Python. After all eight commands, use

```sh
python check_numbers.py recomputed
python plot_figures.py recomputed
```

The solvers use cell-centered finite volumes, zero boundary fluxes and SciPy's variable-order BDF method. The homogeneous comparison in Figure 4(a) uses LSODA. The stored `T_blowup` field gives the first time either computed maximum reaches 10⁶. Corollary 2.4(ii) supplies the mathematical blow-up result. Small negative values near zero reflect solver tolerances.

Figure 4(c) plots half the sum of the two spatial means on 200 cells. The type III fits use 10⁴ ≤ t ≤ 10⁵. The spatial checks average pairs of fine cells before comparing all three fields. The independent Radau check integrates the 50-cell type III system to t = 10⁵.

## Citation

Use [CITATION.cff](CITATION.cff) for software credits and cite [version 2.0.1](https://github.com/KwancheolShin/Global-boundedness-and-stabilization-in-a-Lotka-Volterra-competition-system/tree/v2.0.1). The manuscript authors are listed above.

The authors used Claude (Anthropic), including Claude Fable 5.2, and GPT-6.3 Astra (OpenAI, Ultra reasoning) to help develop and check the simulation and plotting code and prepare the documentation. The authors take responsibility for the results.
