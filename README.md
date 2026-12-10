# Programmable in-network Kerr nonlinearity in a crossing-free microring honeycomb lattice

**Authors:** Yurui Cui, Qianchen Xu, Yinqing Li, Xueying Tian, and Wang Zhang (Jilin University)  
**Status:** manuscript under review.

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

## Trainable mesh feasibility simulation

Run these commands serially from the repository root with the manuscript model's Python dependencies. On Windows, point `TMP`, `TEMP`, `PYTHONPYCACHEPREFIX`, and `MPLCONFIGDIR` to a workspace directory to keep temporary files on that drive. The simulation entry points limit native compute libraries to one thread. They accept an optional absolute `--deadline` ISO 8601 timestamp with a UTC offset.

```text
python models/run_trainable_mesh_cascade.py --out build/trainable/coarse
python models/run_trainable_mesh_cascade.py --refine-from build/trainable/coarse --out build/trainable/refined
python models/run_trainable_mesh_logic.py --stage fit --cascade-dir build/trainable/coarse --out build/trainable/logic
python models/run_trainable_mesh_logic.py --stage test --out build/trainable/logic
python figures/plot_trainable_mesh.py --cascade build/trainable/coarse --refined build/trainable/refined --logic build/trainable/logic --out build/trainable/feasibility
```

To run the three Boolean tasks and controls at the optical condition of the SOI shared-bias cascade winner, use a fresh output directory and independent streams. The bias search fits new phases and thresholds at that same condition.

```text
python models/run_trainable_mesh_logic.py --stage fit --refined-soi build/trainable/refined/cascade_refined_conditions.json --skip-circle --seed-offset 700001 --out build/trainable/refined-logic
python models/run_trainable_mesh_logic.py --stage test --out build/trainable/refined-logic
```

### Cascade

- The main circuit is the manuscript's 13 rings and 15 honeycomb edges. The nominal SOI run uses S4.1's four codewords, 79 mW total, the Table S3 bias voltages, and −3.5 GHz detuning. The AlGaAsOI CW Kerr model uses S5.1's ring optical parameters and 9.48 mW nominal input. The AlGaAsOI sweep uses 10 mW, also the cap for its power continuations.
- The symmetric three-bus field coupling κ ranges from 0.05 to 0.30. At cold round-trip field retention ρ the circulating-power FWHM in phase is `4 asin[(1 − ρ)/(2 sqrt(ρ))]`. This linewidth includes the three bus couplers and linear ring propagation. Intrinsic and external Q use separate logarithmic power-decay rates. The scan ranks by the fewest rings across the four input patterns above `|Φ+ − Φ−| > 0.10 FWHM`, then the mean count and minimum forward power. The refinement includes a finer nominal-bias grid and a shared phase-vector screen. Counts are per mode.
- The edge CSV represents 15 bidirectional links as 30 directed interventions per input pattern with three central-difference steps. At A, add `δ η × (P+ + P−)/2` to `P+` and subtract it from `P−`. The single-edge calculation holds A's incident fields fixed, transmits the field change on the selected edge, holds B's other incident fields fixed, and solves B's local response. The full-network calculation clamps A to the prescribed directional powers and re-solves fields and the other 12 rings. Both hold all external drives and biases fixed. Their difference includes multi-edge paths and feedback. The clamps are numerical interventions. The linear control's scattering is independent of the clamped circulation.
- `cascade_conditions.json` and `cascade_refined_conditions.json` record ring powers, phase splits, cold linewidths, boundary powers, residuals, and branch-sensitivity checks. `cascade_sweep.jsonl`, `cascade_refine_grid.jsonl`, and `cascade_refine_bias.jsonl` retain the parameter screen and unresolved cases. Forward power sums Out1–4. The 18-port balance includes complementary ports, reflections, and Monitor.

### Fixed readout

- The score is `Re(E_Out2)` in `sqrt(W)` with φ₀ = 0, gain 1, and the rule `score >= threshold` for class 1. Each task fits the 15 phases using clean codewords or circle prototypes, then fits the scalar threshold on training samples. XNOR uses the same score direction. XOR/XNOR use S4.1 codes. Three-bit parity uses signs on Input2–4 with Input1 as reference. Circles use independent phases `πx1/2` and `πx2/2` on Input2 and Input3 with inner radii 0.25–0.43 and outer radii 0.72–0.91. The radius gap and phase encoding permit linear interference to separate these two classes.
- Default limits per trained group are 96 proposals, 12 local restarts with up to 100 evaluations each, and up to 6 independently reproduced finalists scored on training data. The same limits apply to linear and tree controls. The fixed-random control uses one seeded phase vector for all tasks and fits a threshold for each. The tree cuts MZI6, MZI10, and MZI15 and retrains with the same budget.
- The shared operating condition is chosen from nominal SOI and two coarse cascade winners using training metrics from the three Boolean tasks. The held-out stage reads the frozen phases and thresholds. It uses separate training and test streams, common perturbations across paired controls within each task, 1% Gaussian relative drive-amplitude jitter rescaled to the prescribed total incident power, and independent additive I/Q noise with σ = 3 × 10⁻⁵ sqrt(W) per quadrature. The Boolean split is 256/512 and the circle split is 128/256. Seeds and codebooks are in the script. The NPZ files contain realized inputs, labels, noise, fields, residuals, and scores. JSON reports include signed noiseless margins and unresolved solve counts.

The simulation concerns CW optical steady states. Initial-state and parameter continuation probes measure numerical branch accessibility. Time-domain stability, carrier dynamics, thermo-optic locking, phase actuator heating, and fabrication tolerances fall outside this feasibility model. The AlGaAsOI comparison retains the AMZI model, ring radius, and topology while substituting the S5.1 ring parameters. Its zero TPA and the low propagation losses screened here are model inputs. Failed solves are labeled unresolved and count as errors on the held-out split.

## Round two time-domain logic

Run from the repository root with the same Python environment. Use a fresh output directory when changing the protocol. On the Windows study machine, source the earlier environment file before running any command. This keeps temporary files and caches on the project drive and sets native compute libraries to one thread. Execute the stages serially.

```powershell
. D:/newpaper/trainable-mesh-results/env.ps1
$round2 = 'D:/newpaper/trainable-mesh-results/round-2'

python models/run_trainable_mesh_round2_diagnostics.py --stage workpoints --out $round2
python models/run_trainable_mesh_round2_diagnostics.py --stage sweeps --out $round2
python models/run_trainable_mesh_round2_diagnostics.py --stage delays --out $round2

python models/run_trainable_mesh_round2.py --stage two --out $round2
python models/run_trainable_mesh_round2.py --stage parity --out $round2
python models/run_trainable_mesh_round2.py --stage three --out $round2
python models/run_trainable_mesh_round2.py --stage detuning --out $round2
python models/run_trainable_mesh_round2.py --stage ablation --out $round2
python models/run_trainable_mesh_round2.py --stage numerics --out $round2
python models/run_trainable_mesh_round2_diagnostics.py --stage extended --out $round2
python models/run_trainable_mesh_round2_diagnostics.py --stage stability --out $round2
python models/run_trainable_mesh_round2.py --stage delayed-logic --out $round2

python models/summarize_trainable_mesh_round2.py --out $round2
python figures/plot_trainable_mesh_round2.py --data $round2 --out "$round2/figures"
```

Search-budget sensitivity of the full-versus-tree gap (separate output directory; the first 64 pool candidates match the base run, and seeds, noise and qualification are unchanged):

```powershell
python models/run_trainable_mesh_round2_budget.py --out "$round2-budget"   # pool 256, 126 proxy evals/restart, 28 clean screens, 5 finalists
python models/run_trainable_mesh_round2_budget.py --out "$round2-budget" --summarize-against $round2
```

Use `--deadline-epoch` on the coverage runner to set a Unix-seconds cutoff. Per-function JSON and NPZ files are checkpoints. The summary audits fit-file hashes, recomputes training and holdout decisions from saved samples, and preserves all prespecified functions in the denominator.

### Optical model and branch preparation

- The state is `b = a/sqrt(tau_rt)`, where `|a|²` is energy in J and `|b|²` is circulating power in W. Each port field has units of `sqrt(W)`. Equations S20–S23 give the linear amplitude decay `(3*kappa² + alpha0*L)/(2*tau_rt)`, the `-i*kappa` bus radiation term, and the `-i*kappa/tau_rt` incident-field drive term in the equation for `b`. The pump detuning is `f_pump - f_ring`, and a positive Kerr coefficient increases that detuning in the `-i*DeltaOmega*b` convention. The cold frequency is the design's `f0_hz`. The magnitude and sign of the complex 1/3 drop coefficient are compared with the transfer matrix around that common zero. The TCMT Lorentzian FWHM is `gamma/pi` in Hz when the amplitude decay `gamma` is in inverse seconds.
- The main integrator retains both carrier-phase AMZI matrices and closes their envelope feedback instantaneously. It uses exponential midpoint integration of the nonlinear term and the exact affine forcing over each step in the linear part. The diagnostic RK4 calculation restores both physical envelope delays (approximately 0.560 and 1.087 ps) with fractional history interpolation. TCMT represents one resonant mode per direction. The comparison transfer matrix retains the three finite ring segments and a round-trip denominator, which produces small isolated-line and same-branch complex-field differences. No dynamical thermal, carrier, actuator, or disorder mechanism is included in the nominal optical equations.
- Each independent pattern or noisy realization starts with zero cavity field and zero optical input. The field envelope interpolates across the square roots of the power fractions `0, 1/4, 1/2, 3/4, 1` over 1.6 ns, followed by constant input. The study uses 8 ps integration steps for training and holdout. The stop rule checks a 0.4 ns window of field and state drift and the terminal RHS residual, after at least 1.2 ns of hold and up to 32 ns. The Out2 drift limit is `3e-6 sqrt(W)`. The state drift and residual limits are `2e-4`, scaled by the state amplitude and, for the residual, the photon decay rate. Failed trajectories count as incorrect and disqualify the fit from verified coverage.
- The operational AlGaAsOI condition is fixed at 10 mW, `kappa=.05`, `alpha0=.1 dB/cm`, pump detuning `-.6 GHz`, and the S5.1 optical coefficients. The two power diagnostics deliberately reach 1.5 times their separate work points, or 15 mW for AlGaAsOI and 118.5 mW for SOI. Their compact fixtures contain the round-one frozen inputs, bias vectors, and distinct candidate transfer roots. Direction comparisons require both endpoints at a given power to meet the settling rule. The 2% state separation criterion and the `3e-5 sqrt(W)` field comparison tolerance are exported with state/field distances and bracket status. Delay checks use a separate all-outgoing-port drift criterion at the same field tolerance as Out2 settling.

### Paired function coverage

- The only optimized circuit settings are 15 AMZI phases, and each fit obtains one scalar threshold from training. Every family uses `Re(E_Out2)` at unit gain with class 1 for scores at or above the threshold. The tree opens MZI6, MZI10, and MZI15. Both topologies have their own retrained linear controls. The fixed-random control uses one phase vector for every function and fits only its threshold.
- Each trained family receives the same search limits. A 64-vector phase pool is shared across functions of a given input size. Fully resolved zero-start clean trajectories supply the scores and starting states for the pool wherever possible. Other candidates may use a stationary TCMT proxy. If neither route supplies a candidate with all clean scores, partially resolved clean candidates can receive the same noisy training and test protocol and carry an unresolved status. Up to three gradient restarts with 42 proxy evaluations apiece refine candidates with complete proxy scores. Up to 14 additional phase vectors receive clean zero-start checks, followed by separately zero-starting every noisy training sample for each of up to three finalists. Fitted test candidates are locked to their bias and threshold before any held-out samples for that batch are evaluated. Stationary roots and proxy scores never count toward coverage.
- There are 256 training and 512 independently seeded holdout draws per function, balanced across codewords. The stages share an input-size-specific noise realization across controls. They use 1% Gaussian relative drive-amplitude jitter with total power renormalized to 10 mW, and additive I and Q noise of `3e-5 sqrt(W)` per quadrature. Coverage requires at least 95% held-out accuracy and fully resolved training, nominal codeword, and holdout trajectories. The summary keeps unresolved fits and absent evaluation separate. Comparison against the transfer model uses the same complex port convention and frozen threshold, on clean codewords with cold and dynamically seeded transfer initializations.
- The binary Function ID is `sum(label[i] * 2**i)` for ascending input codewords. All 16 two-input functions are scheduled. Of the 40 three-input functions, 24 are nonseparable with respect to a linear threshold, including parity. The prespecified list is generated by exact small-integer threshold enumeration and a reproducible stratified draw. XOR has ID 6 and parity-3 has ID 150.
- The SPM and XPM Kerr multipliers are 1 for same-direction circulation and 2 for opposite-direction circulation, respectively. Setting one multiplier to zero leaves the other at its baseline value. The SPM-only and XPM-only meshes each retrain their phases and threshold on the same budget. AlGaAsOI TPA is zero throughout. The detuning stage adds a static resonance shift while holding the pump frequency, phases, total power, and threshold fixed. The common offsets span both signs through half the cold linewidth, and five paired seeds generate independent offsets normalized to the same RMS across the 13 rings.

## Scope and limitations

- This is a numerical study. No fabricated device or experimental data are included.
- The manuscript LaTeX source and the vector render `zongtu.pdf` are not included; Fig. 1 is reproduced from the rendered artwork in `data/artwork/` by `figures/assemble_schematics.py`.
- The commercial photonic circuit simulator is not included; only its exported results are provided.
- The artwork in `data/artwork/` is illustrative and is not a fabrication-ready layout.
- The p-i-n/thermal results use a lumped, first-order per-ring model with the assumptions documented in `models/pin_and_power.py` and `models/thermal_tcmt.py`; they are model estimates, not device-calibrated worst-case predictions.

## License

MIT License; see `LICENSE`.

## Contact

Please open a GitHub issue for questions about the code or data.

## Optics Express revision: single-node checks, SOI example verification and figures

These scripts support the Optics Express manuscript ("Bias-tunable direction-dependent Kerr phase in six-port microrings and its cascade through a crossing-free microring mesh"). They expect the round-1 and round-2 result folders in `../trainable-mesh-results/` (the default; see the `--results` option of the figure script).

```powershell
. D:/newpaper/trainable-mesh-results/env.ps1     # TMP and BLAS threads on D:, one thread
# Single node: 0.210 power-transmission difference, measurable P_outW/P_ref, common-mode shift,
# separate cross-Kerr / cross-TPA ablation of C_XOR, design map (Fig. 2e), heater power (~25 s)
python models/check_single_node_and_ablations.py          # -> data/reference/oe_single_node_and_ablations.json
# Zero-start TCMT replay of the frozen round-1 SOI example (79 mW): clean patterns, 3x512 held-out
# samples, and a 0 -> 118.5 -> 0 mW sweep (about 1 min in total)
python models/run_soi_example_tcmt.py --stage patterns --out ../trainable-mesh-results/round-3-soi-example
python models/run_soi_example_tcmt.py --stage heldout  --out ../trainable-mesh-results/round-3-soi-example
python models/run_soi_example_tcmt.py --stage sweep --variants full --out ../trainable-mesh-results/round-3-soi-example
# Figures 1-5 of the manuscript (vector PDF + PNG)
python figures/plot_oe_figures.py --out build/oe_figures
```

Copies of the three round-3 summary files are in `data/reference/oe_round3/`.

Definitions used in the manuscript:
- `through_power_transmission_difference` = |T⁺_WW|² − |T⁻_WW|² of the two ring modes (0.210 at 50 mW, θ = 0.25π, −3.5 GHz, instantaneous Kerr+TPA, lossless AMZI). `complex_through_difference_abs` = |T⁺_WW − T⁻_WW| (0.225, the number quoted in the earlier letter). The measurable quantities are `P_outW_over_Pin` and `P_ref_over_Pin`, the powers leaving the AMZI.
- The ablation "cross Kerr off" sets only the cross-phase factor to 0 (cross-TPA kept); "cross TPA off" does the opposite.

Limits: instantaneous Kerr model; heating and carriers are not included in these scripts; the TCMT replay uses the instantaneous AMZI connection (the arm-delay check is in round 2).
