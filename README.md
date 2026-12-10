# Programmable in-network Kerr nonlinearity in a crossing-free microring honeycomb lattice

**Authors:** Yurui Cui, Qianchen Xu, Yinqing Li, Xueying Tian, and Wang Zhang (Jilin University)  
**Status:** submitted to *Optics Letters*; the DOI will be added after publication.

This repository contains the numerical model, archived data, and figure-generation scripts for the manuscript. The study is numerical; no experimental data are included.

## Repository layout

```
honeycomb-kerr-lattice/
├── data/
│   ├── artwork/          # rendered schematics used by Fig. 1 and Fig. S3
│   ├── exports/          # unit/network arrays and commercial-simulator exports
│   ├── inputs/           # design and mode-solver parameters
│   └── reference/        # archived result JSON/CSV used by the figures and tables
├── figures/              # figure-generation scripts (Fig. 2, Fig. 3, Fig. S1-S8)
├── models/               # physical model, RC/ONN runs, p-i-n/thermal model, audits
├── requirements.txt
├── LICENSE
└── README.md
```

`data/artwork/` contains the rendered schematics (illustrative artwork, not fabrication-ready layouts). `data/exports/` contains the unit-level arrays and the exports of the commercial photonic circuit simulator. `data/reference/` contains the archived result files used by the figure scripts and tables; these are the versions used for the manuscript.

## Requirements

- Python 3.12 (tested with 3.12.10; the versions pinned in `requirements.txt` are those used for the archived results)
- CPU only; no GPU is required
- A C compiler is not required

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Reproducing the figures

All scripts resolve paths relative to the repository root and write their outputs to `build/figures/` (ignored by git). Run them from any directory:

```bash
python figures/assemble_schematics.py
python figures/plot_fig2_unit.py
python figures/plot_fig3_apps.py
python figures/plot_fig_S1_S2_S4_S5.py
python figures/plot_fig_S6_S8.py
python figures/plot_fig_S7.py
```

The scripts are lightweight; they only read the archived arrays/JSON under `data/`. The outputs are PNG/PDF files in `build/figures/`.

### Figure and table map

| Manuscript item | Script | Input data | Output |
|---|---|---|---|
| Fig. 1 | `figures/assemble_schematics.py` | `data/artwork/architecture_panels_abc.png`, `data/artwork/three_cell_topology.png` | `build/figures/fig1_architecture.png` |
| Fig. 2 | `figures/plot_fig2_unit.py` | `data/inputs/design.json`, `data/inputs/mode_parameters.json`, `data/exports/nonlinear_unit_verification.npz` | `build/figures/fig2_unit.pdf`, `.png` |
| Fig. 3 | `figures/plot_fig3_apps.py` | `data/exports/onn_verification_summary.json`, `data/reference/revision_part2_rc_r1_r4_r6_r7_r9.json`, `data/reference/bias_results.json` | `build/figures/fig3_apps.pdf`, `.png` |
| Fig. S1 | `figures/plot_fig_S1_S2_S4_S5.py` (`make_fig_s1`) | `data/exports/linear_6port_bias_sweep.npz`, `data/exports/step1_verification_summary.json` | `build/figures/fig_S1.png` |
| Fig. S2 | `figures/plot_fig_S1_S2_S4_S5.py` (`make_fig_s2`) | `data/exports/nonlinear_unit_verification.npz` | `build/figures/fig_S2.png` |
| Fig. S3(a) | `figures/assemble_schematics.py` | `data/artwork/three_cell_topology.png` | `build/figures/fig_S3.png` |
| Fig. S3(b) | `figures/assemble_schematics.py` | `data/artwork/circuit_schematic.png` (screenshot from the commercial simulator) | `build/figures/fig_S3.png` |
| Fig. S4 | `figures/plot_fig_S1_S2_S4_S5.py` (`make_fig_s4`) | `data/exports/onn_and_network_sweeps.npz` | `build/figures/fig_S4.png` |
| Fig. S5 | `figures/plot_fig_S1_S2_S4_S5.py` (`make_fig_s5`) | `data/exports/onn_and_network_sweeps.npz`, `data/exports/onn_verification_summary.json` | `build/figures/fig_S5.png` |
| Fig. S6 | `figures/plot_fig_S6_S8.py` (`make_updated_fig_s6`) | `data/reference/revision_part1_r8_r2_r1.json`, `data/reference/revision_part2_rc_r1_r4_r6_r7_r9.json` | `build/figures/fig_S6.png` |
| Fig. S7 | `figures/plot_fig_S7.py` | `data/reference/reconfigurability_summary.json`, `data/reference/bias_results.json` | `build/figures/fig_S7.png` |
| Fig. S8 | `figures/plot_fig_S6_S8.py` (`make_fig_s8`) | `data/reference/revision_part1_r8_r2_r1.json`, `data/reference/revision_part2_rc_r1_r4_r6_r7_r9.json`, `data/reference/pin_results.json`, `data/reference/bias_results.json` | `build/figures/fig_S8.png` |
| Table 1 | static CSV (no script) | `data/reference/table_1.csv` | — |
| Table S1 | static CSV (no script) | `data/reference/table_S1.csv` | — |

`data/reference/table_1.csv` includes the `crossings` column and the DOI list used for the comparison table. The typeset Table 1 may omit some columns for space; the CSV is the complete transcription. `data/reference/table_S1.csv` lists the device parameters used by the model.

## Reproducing the bias selection and the p-i-n condition

`models/rerun.py` is the entry point for the five-bias protocol and the unified SOI p-i-n operating condition. It writes checkpoints and results under `build/rerun/`; it does not overwrite the archived files in `data/reference/`.

```bash
# fast audits only
python models/rerun.py --stage audits

# five-candidate NARMA-10 bias selection and paired tests
python models/rerun.py --stage bias

# unified SOI p-i-n burst condition and thermal model
python models/rerun.py --stage pin

# both stages
python models/rerun.py --stage all
```

- **Bias selection.** Five candidates are used: nominal, balanced 50/50, central-hex +0.35 V, 0.70x nominal, and zero bias. For each platform, the selected bias is the one with the smallest mean NARMA-10 I/Q NMSE on seeds 3026-3035; the result is then reported on seeds 2026-2035. The selected biases are central-hex +0.35 V for SOI and zero bias for AlGaAsOI. Output: `build/rerun/bias_results.json`; checkpoints: `build/rerun/checkpoints/`.
- **p-i-n condition.** The p-i-n run uses 79 mW peak total input, a 0.15% duty cycle, +3.5 GHz detuning, 15 V reverse bias, and `tau_fc = 12.2 ps`; the thermal model is a first-order per-ring model with Joule heating. The configuration is written to `build/rerun/checkpoints/pin/operating_condition.json`; the results are in `build/rerun/pin_results.json`. The implementation is in `models/pin_and_power.py` and `models/thermal_tcmt.py`.
- **Audits.** `--stage audits` writes `build/rerun/model_audits.json` (input-power, phase-reference, and boundary-port audits).
- **Source-hash guard.** On the first run, `rerun.py` stores hashes of the source files in `build/rerun/checkpoints/source_hashes_initial.json` and refuses to continue if the code or inputs change afterwards. Use a fresh clone (or remove `build/rerun/`) when changing the code.
- **Runtime.** The figure scripts are fast. The full `--stage all` is the expensive step; start with `--stage audits` or `--stage bias` if you only need to check the protocol.

For a quick check of the saved bias statistics without rerunning the simulations:

```bash
python models/summarize_bias.py
```

This recomputes the five-candidate selection and the paired tests from `data/reference/bias_results.json` and writes `build/summary/bias_summary.json`.

## Commercial simulator dependency

The following results involve a commercial photonic circuit simulator:

- the circuit-sweep arrays (`ic_fields` in `data/exports/linear_6port_bias_sweep.npz`; `ic_theta_norm` in `data/exports/nonlinear_unit_verification.npz`);
- the `lsf_*`/`ic_*` metrics in `data/exports/step1_verification_summary.json` and `data/exports/ic_verification_metrics.json`;
- the `circuit_sim_*` fields in `data/reference/revision_part1_r8_r2_r1.json` (used by Fig. S6(a));
- the circuit screenshot in `data/artwork/circuit_schematic.png` (Fig. S3(b)).

The simulator itself is not redistributed. Its exported outputs are included under `data/exports/` and in the `circuit_sim_*` fields, so the figures and tables can be regenerated without the simulator. The Python scripts do not call the simulator. The remaining panels use the Python model in `models/`.

## Model and data provenance

- `models/honeycomb_paper_model.py` implements the exact 13-ring, 15-AMZI steady-state model (Eqs. 1-5 of the manuscript).
- `models/run_onn_and_network_sweeps.py`, `run_rc_benchmarks.py`, `run_r4_r6_r7_r9_rc_suite.py`, `run_r8_r2_r1_physics.py`, and `run_reconfigurability_study.py` are the scripts that produced the archived JSON/arrays; their default output directory is `build/legacy/`.
- `models/audits.py` contains the shared input-power, phase-reference, and 18-boundary-port audits.
- `models/thermal_tcmt.py` contains the first-order per-ring thermal TCMT model.
- `models/bias_statistics.py` contains the paired t-test/Wilcoxon helpers.

The archived files in `data/` are the versions used for the manuscript. Reruns write to `build/`; compare the new files with the archived ones if you are checking reproducibility.

## Scope and limitations

- This is a numerical study. No fabricated device or experimental data are included.
- The manuscript LaTeX source and the vector render `zongtu.pdf` are not included; Fig. 1 is reproduced from the rendered artwork in `data/artwork/` by `figures/assemble_schematics.py`.
- The commercial photonic circuit simulator is not included; only its exported results are provided.
- The artwork in `data/artwork/` is illustrative and is not a fabrication-ready layout.
- The p-i-n/thermal results use a lumped, first-order per-ring model with the assumptions documented in `models/pin_and_power.py` and `models/thermal_tcmt.py`; they are model estimates, not device-calibrated worst-case predictions.

## Citation

Y. Cui, Q. Xu, Y. Li, X. Tian, and W. Zhang, "Programmable in-network Kerr nonlinearity in a crossing-free microring honeycomb lattice," submitted to Optics Letters (2026). Please cite the published version once available.

## License

MIT License; see `LICENSE`.

## Contact

Please open a GitHub issue for questions about the code or data.
