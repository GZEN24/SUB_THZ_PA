# Reproducibility

This file says which script produces which stored result, which paper element each result feeds, what was re-run from the raw
data for this release (and how closely it matched), and what is not reproducible from this repository.

## 1. Environment

- Verification environment: Python 3.13, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, pandas 3.0.5 (Linux, 2 vCPU, 8 GB RAM).
  The versions used for the paper's original runs were not recorded (⚠); `requirements.txt` lists untested lower bounds.
- Memory: the long records (condition D, 10 folds) need about 3 GB per process. Do not run two of them at once on an 8 GB machine
  (this was observed: the second process was killed by the out-of-memory killer).
- No GPU, no random initialisation except `code/e3.py` (fixed seed 0). All other scripts are deterministic.

## 2. Data

Not included. See `data/README.md` for sources and `data/checksums.sha256` (29 files; the copies used for this release match).

## 3. Run order and what each script produces

All paths are relative to the repository root; outputs go to `results_rerun/` unless a different `PA_RESULTS_DIR` is set.

| Script (run from anywhere) | Command | Writes (stored copy in `results/`) | Feeds in the paper |
|---|---|---|---|
| `code/nested3.py` | library | none | the frozen estimators: ridge fits of Levels I, II (additive, Hammerstein) and III on a common lag support -3..8; fold generators; band metrics |
| `code/nested2.py` | `python code/nested2.py A` (also `B`, `C`, `D`) | `res2_{A,B,C,D}.json` | Sec. 4 (held-out NMSE per level and fold; Table 2, Table A1) |
| `code/newrun.py` | `python code/newrun.py BR` (also `OD`, `CH`) | `res3_{BR,OD,CH}.json` | Appendix A cross-class records (Brno, OpenDPD, Chalmers) |
| `code/make_residual_spectra_cache.py` | `python code/make_residual_spectra_cache.py <outdir>` | `figure_residual_spectra.npz` | Figs. 2 and 4 (held-out residual spectra of the four levels, A-D) |
| `code/e3.py` | `python code/e3.py` | `e3.json` | Appendix B, learning curves (D1, OpenDPD APA, Brno 320 SC) |
| `code/e8.py` | `python code/e8.py C` (also `D1`, `D2`, `D3`) | `res4_{C,D1,D2,D3}.json` | Sec. 5 and Appendices C-E: CW-anchored cascade, AM/PM sign, EVM/ACPR chain proxy |
| `code/e7p.py` | `python code/e7p.py` | `res5_e7_baselines.json` | Appendix D, parametric CW baselines (Rapp, Saleh, Ghorbani, polynomial) |
| `code/e9_compression.py` | `python code/e9_compression.py` | `res6_compression.json` | Sec. 5, static compression in the Hammerstein factorization |
| `code/e10_final_map.py` | `python code/e10_final_map.py` | `res7_final_map.json`, `res7_map.json` | Sec. 4.4 condition-to-structure map, relevance rule, chain-proxy metrics |
| `code/make_behavior_params_v1.py` | `python code/make_behavior_params_v1.py` | `res8_model_params.json`, `res8_response_summary.json` (+ figures) | Fig. 3 (extracted Hammerstein behaviour) |
| `code/make_figs.py` | `python code/make_figs.py results results_rerun/figs_makefigs` | `fig_nested, fig_adjband, fig_learning, fig_baselines, fig_cascade, fig_chain` (+ `fig_cwanchor`, superseded), `tab_nested, tab_cw, tab_cascade, tab_sign, tab_chain, tab_audit` | figures and tables of the same names |
| `code/make_behavior_figs.py` | `python code/make_behavior_figs.py` | `fig_hier, fig_resp, fig_resid_AB, fig_resid_CD, fig_interface` (+ `fig_map`, superseded) | figures of the same names (reads `res8_*` and the residual cache) |
| `code/revision/w1.py` | `python code/revision/w1.py` | `revision/w1_rows.npz` | round 1, Level-II choice inside the training rows (basis of Appendix F) |
| `code/revision/w2.py` | `python code/revision/w2.py` | `revision/w2_res.json` | Appendix G, training support and ridge sensitivity on A-C |
| `code/revision/w4.py` | `python code/revision/w4.py` | `revision/w4_res.json`, `revision/coef_{A,B,C}.json` | Appendix H, fixed coefficient sets on an unseen modulation; Supplementary S1 |
| `code/revision/w3.py`, `w3tab.py` | `python code/revision/w3tab.py` | `revision/Figures/tab_cwcons.tex` | Appendix I, consistency of the CW and waveform datasets |
| `code/revision/build_tables.py` | `python code/revision/build_tables.py` | `revision/Figures/tab_{selnest,lcAC,ridge,fixed,coef}.tex` | Appendices F-H tables |
| `code/revision/nest_bd.py` | `python code/revision/nest_bd.py` | `revision/nest_bd.json` | round 2, Appendix F primary result for B and D (and the sensitivity check) |
| `code/revision/nest_summary.py` | `python code/revision/nest_summary.py` | `revision/nest_primary_BD_regenerated.json` (equals the stored `nest_primary_BD.json`) | Table 2 rows B and D, Sec. 4.1-4.2 numbers, Fig. 5 |
| `code/revision/norm_invariance_check.py` | `python code/revision/norm_invariance_check.py` | console | Sec. 2: normalization constants do not change the held-out NMSE |
| `code/revision/fig5_map.py` | `python code/revision/fig5_map.py results results/revision/nest_primary_BD.json <outdir>` | `fig_map.pdf` | Fig. 5 (final) |
| `code/revision/fig6_cwanchor.py` | `python code/revision/fig6_cwanchor.py results <outdir>` | `fig_cwanchor.pdf` | Fig. 6 (final, "CW additive") |
| `code/revision/fig_lc_AC.py`, `fig_nested_fix.py` | see script headers | `fig_lc_AC.pdf`, `fig_nested.pdf` | Appendix G figure, Appendix A figure (final) |
| `code/revision/final_tables.py` | `python code/revision/final_tables.py <make_figs_out> <build_tables_out> <outdir>` | `tab_cw.tex`, `tab_nested.tex`, `tab_selnest.tex` in their final (round-2) form | Table 4, Table A1, Table A6 |

Other scripts: `code/e2.py`, `code/e5.py`, `code/e6.py` are exploratory (console output); `e5.py` is also imported by `e7p.py` and `e8.py`.
`code/revision/base.py`, `w4d.py`, `w4d2.py`, `w4d3.py` are round-1 diagnostics (console output). They were not re-run for this release.

Internal names: `M0` Level I, `M1a` Level II additive, `M1H` Level II Hammerstein, `M2` Level III.
Per-record result files contain one entry per condition, record and fold (`nmse`, `adj`, `bnm`, `tr`).
`results/res7_map.json` applies the relevance rule and gives the condition-to-structure map.

## 4. Verification status of this release

Every item below was re-run from the raw data in the environment of section 1 and compared with the stored file
(`tools/compare_results.py`, tolerance 1e-6 dB unless stated).

| Check | Result |
|---|---|
| `tests/test_smoke.py`: C1, instance 20 re-fit vs `res2_C.json`; `nest_summary.py` vs stored `nest_primary_BD.json` | PASS (worst 4.0e-9 dB; summary identical) |
| `nested2.py` A, B, C, D vs `res2_{A,B,C,D}.json` | all match, max diff 1.4e-8 dB (D: 3.5e-9) |
| `newrun.py` OD, BR vs `res3_*.json` | match, max diff 2.0e-8 dB |
| `newrun.py` CH vs `res3_CH.json` | max diff 1.7e-6 dB (Chalmers record; above the 1e-6 tolerance, far below any reported digit) |
| `make_residual_spectra_cache.py` vs `figure_residual_spectra.npz` | match, max relative diff 1.5e-7 (28 arrays; 1.3 min) |
| `e3.py` vs `e3.json` | match, max diff 8.8e-8 dB |
| `e8.py` C, D1, D2, D3 vs `res4_*.json` | match, max diff 8.9e-9 |
| `e7p.py` vs `res5_e7_baselines.json`; `e9_compression.py` vs `res6_compression.json` | match, max diff 2.9e-12 and 2.0e-10 |
| `e10_final_map.py` vs `res7_map.json`, `res7_final_map.json` | match, max diff 1.5e-7 dB |
| `make_behavior_params_v1.py` vs `res8_*.json` | match, max diff 3.4e-8 |
| `nest_bd.py` vs `revision/nest_bd.json` | identical (diff 0) |
| `w1.py` | re-run; per-condition summaries equal the Appendix F primary and sensitivity values (A 4.95/0.79, B 1.08/0.63, C 3.55/0.92); stored copy `revision/w1_rows.npz` |
| `norm_invariance_check.py` | C1 segment 20: 1.52e-9 dB; D1: 5.68e-9 dB (largest change in held-out NMSE when the normalization constants come from the training rows only) |
| `make_figs.py` tables `tab_cascade, tab_sign, tab_chain, tab_audit` | byte-identical to `paper/tables/` |
| `final_tables.py` output `tab_cw, tab_nested, tab_selnest`; `w3tab.py` output `tab_cwcons`; `build_tables.py` output `tab_lcAC, tab_ridge, tab_fixed, tab_coef` | byte-identical to `paper/tables/` |
| `tools/check_S1.py` | Supplementary S1 equals `coef_{A,B,C}.json` (max diff 5e-9, i.e. the CSV's 10 digits) |
| Figures regenerated by `make_figs.py`, `make_behavior_figs.py`, `fig5_map.py`, `fig6_cwanchor.py`, `fig_lc_AC.py`, `fig_nested_fix.py` | all run; `fig_lc_AC` and `fig_nested` identical to the paper's at 80 dpi, `fig_map` checked by eye (same content); the others differ only in raster details |
| Not re-run for this release | `w2.py` (Appendix G), `w4.py` (Appendix H) and `w3.py`; their stored outputs are used by `build_tables.py`, and the tables built from them are byte-identical to the paper's |

Timings in this environment (single process): `nested2.py D` 6.5 min, `nest_bd.py` 6.6 min, `w1.py` 6.6 min, `e10_final_map.py` 3.8 min,
`norm_invariance_check.py` 3.1 min, `newrun.py CH/BR` 2.5 min each, `make_behavior_params_v1.py` 1.9 min, `e3.py`, `e8.py D*`, `newrun.py OD` about 1 min,
the other scripts a few seconds.

## 5. Known gaps (⚠)

1. `results/figure_residual_spectra.npz` (residual spectra shown in Figs. 2 and 4) was first written by an audit harness that is not in
   this repository. It is shipped as a stored result and `make_behavior_figs.py` only plots it; `code/make_residual_spectra_cache.py`
   regenerates it from the data (re-run: max relative difference 1.5e-7 over all 28 arrays).
2. The figure PDFs regenerate with the same data and layout, but pixel-level details (hatch phase, a one-pixel size difference) depend on
   the matplotlib version. `paper/figures/` holds the figures as submitted.
3. Hand edits of round 2 that are now scripted: Table 4 column label, Table A1 row D, Table A6 column order (`final_tables.py`).
4. `results/res_{A,B,C,D}.json` (the first nested protocol, superseded by `res2_*`) and the early experiment scripts are not part of the release.
5. The Chalmers record was collected through the RF WebLab service on 2026-04-27 (`data/collection/`, see `data/README.md`); re-collecting gives a new measurement, not the same record.
6. The stored results were produced by the authors' original runs; where this release re-ran them, the differences are listed in section 4.
