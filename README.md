# SUB_THZ_PA

Code, stored results and supplementary data for the paper

> G. Zakka El Nashef and H. Ghanem, "Operating-Condition-Dependent Behavioral Structure Selection for Sub-Terahertz
> Power Amplifiers in RF-Chain Simulation," *Eng* (MDPI), vol. 7, no. 12, art. 684, 2026.
> **DOI: [10.3390/eng7120684](https://doi.org/10.3390/eng7120684)** (open access, CC BY 4.0).

## What the study does

Three nested behavioral levels of a power-amplifier (PA) model are compared under one common lag support (-3 to 8):
**Level I**, a static AM/AM-AM/PM nonlinearity; **Level II**, linear dynamics, realized either as an additive FIR or as a
Hammerstein cascade; **Level III**, nonlinear memory. A predeclared sequential held-out NMSE rule decides, per
operating condition, which capability the measurement supports (gain > 1.5 dB and larger than the sample SD). The paper applies it
to four public sub-THz conditions (134 GHz at 7 and 1 GBd, 280 GHz, 309 GHz) and uses the result for a PA block in RF-chain simulation.

| Code name (in scripts and JSON) | Paper name |
|---|---|
| `M0` | Level I, static nonlinearity |
| `M1a` | Level II, additive realization |
| `M1H` | Level II, Hammerstein realization |
| `M2` | Level III, nonlinear memory |

## Quick start

```bash
git clone https://github.com/GZEN24/SUB_THZ_PA.git
cd SUB_THZ_PA
pip install -r requirements.txt
# 1. get the data (not redistributed): follow data/README.md, then verify
cd data/raw && sed -E 's/^([0-9a-f]+)  (.*)  \([0-9]+ bytes\)$/\1  \2/' ../checksums.sha256 | sha256sum -c - ; cd ../..
# 2. one-minute smoke test: re-fits record C1 and compares with the stored result
python tests/test_smoke.py
```

Everything the scripts write goes to `results_rerun/` (git-ignored), never over the stored results in `results/`.
Compare a re-run with the stored results: `python tools/compare_results.py results_rerun results`.

## Layout

```
code/                    estimators (nested3.py), data loaders, experiment drivers, figure scripts
code/revision/           scripts of the two revision rounds (Appendices F-I, Figs. 5-6, normalization check)
results/                 stored JSON/NPZ results behind the paper's tables and figures (read-only reference)
results/revision/        stored intermediate files of the revision-round scripts
supplementary/           S1_fixed_coefficient_sets.csv: fixed coefficient sets of Appendix H (174 Level-III coefficients per condition)
paper/figures, tables    the figures and LaTeX tables as they appear in the accepted paper
data/                    data instructions and checksums (no data files)
tests/, tools/           smoke test, result comparison, S1 check
REPRODUCIBILITY.md       script -> result -> paper-element map, run order, resources, verification status, known gaps
```

## Data

The measurements come from DaRUS (10.18419/DARUS-5816 and 10.18419/DARUS-5127), plus three cross-class record sets
(Brno OFDM, Chalmers RF WebLab, OpenDPD). None is redistributed here; see `data/README.md`.

## Citation

Use `CITATION.cff` (GitHub's "Cite this repository" button) or the paper above:

```bibtex
@article{ZakkaElNashef2026PA,
  author  = {Zakka El Nashef, Georges and Ghanem, Haitham},
  title   = {Operating-Condition-Dependent Behavioral Structure Selection for Sub-Terahertz Power Amplifiers in RF-Chain Simulation},
  journal = {Eng},
  publisher = {MDPI},
  year    = {2026},
  volume  = {7},
  number  = {12},
  pages   = {684},
  doi     = {10.3390/eng7120684}
}
```

## Licence

Code: MIT (`LICENSE`). The measurement data keep their original licences. The figures and tables in `paper/` are the authors'
own material from the published article.

## Contact

Corresponding author: Georges Zakka El Nashef, College of Engineering and Technology, American University of the Middle East, Kuwait
(georges.el-nashef@aum.edu.kw).
