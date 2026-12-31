# Reproducibility guide

This guide follows the Measurement manuscript, *System-level energy and latency measurements of neuromorphic battery state-of-health estimation*. Table numbers refer to that manuscript. The repository preserves the experiment identifiers used during the study.

## 1. Verify saved results without hardware

From the repository root:

```bash
sha256sum -c SHA256SUMS.txt
python -m pip install -r requirements.txt
python validation/run_checks.py
python figures/build_figure_data.py
python figures/plot_results.py
```

Run the SHA-256 check **before** regenerating files if byte-for-byte comparison with the archived outputs is required (PDF metadata and plot rendering can differ across environments). The validation scripts write the CSVs described in [validation/README.md](validation/README.md). They do not train models or measure energy. The plotting scripts generate independent verification figures, not exact copies of the manuscript figures.

## 2. Manuscript-to-artifact index

Paths are relative to the repository root. The links lead to the retained records; a directory link indicates multiple original files. The checks cover the reported values implemented by the three validation scripts, not every entry or claim in the manuscript.

| Table | Experiment or evidence | Saved source and verification |
| --- | --- | --- |
| 1 — prior work | Literature review | Published studies cited in the manuscript; not an experimental output of this repository. |
| 2 — data and voltage windows | IC preparation, D1–D3 | [Dataset sources and cell selection](data/README.md); [preprocessing](code/preprocessing/README.md). The original downloads and derived IC arrays must be regenerated locally. |
| 3A — deployment stages | E29E2; E33D; physical validation | [Selected E29E2 metrics](results/E29E2_Followup/selected_metrics.csv), [E33D held-cell metrics](results/E33D_Akida1_Native_Validation_v1_cpu_full/held_cell_results.csv), [physical reports](hardware/recovered/E33D_physical), [first-RPT sensitivity](validation/first_rpt_summary.csv). |
| 3B — input comparisons | E29E2 | [All metric rows](results/E29E2_Followup/metrics_all.csv), [held-cell prediction files](results/predictions/raw), [reference gains](validation/reference_gains.csv), [paired cell errors](validation/reference_by_cell.csv). |
| 3C — controls | E29D2 | [All metrics](results/E29D2_Followup/metrics_all.csv), [selected controls](results/E29D2_Followup/selected_metrics.csv). |
| 4A — hardware performance, conversion | E33D | [Physical model summary](validation/physical_model_summary.csv), [original physical reports](hardware/recovered/E33D_physical), [conversion metrics](results/E33D_Akida1_Native_Validation_v1_cpu_full/held_cell_results.csv), [model-bundle checks](validation/bundle_checks.csv). |
| 4B — paired cell differences | E33D | [Physical model summary](validation/physical_model_summary.csv), [run metrics incl. first-RPT exclusion](validation/prediction_run_metrics.csv). Average five seeds per cell/architecture, then subtract FLAT RMSE from GAP RMSE. The paper uses 50,000 paired cell resamples (stratified by cohort for the pooled estimate); exact bootstrap code/seed is not in the offline checks. |
| 5A — mapped model resources | Physical resource tests | [Resource logs](hardware/05_Kaynak_2026-12-09/resources09.jsonl), [shape records](hardware/05_Kaynak_2026-12-09/shapes.json), [resource tables](hardware/05_Kaynak_2026-12-09/tables.json). |
| 5B — model storage | E34 V3, E33D | [Baseline summary](results/E34_V3_results/cell_balanced_summary.csv), [E33D FBZ sizes](results/E33D_Akida1_Native_Validation_v1_cpu_full/held_cell_results.csv), [original FBZ bundles](hardware/model_bundles). |
| 5C — arithmetic estimates | Architecture calculations | [E29 notebooks](code/notebooks/E29), [E33D locked design](results/E33D_Akida1_Native_Validation_v1_cpu_full/design_LOCKED_BEFORE_TEST.json), [resource shapes](hardware/05_Kaynak_2026-12-09/shapes.json). Multiply MAC count by 4.6 pJ for FP32 or 0.3 pJ for integer multiply/add, then convert to µJ. This is an operation-count estimate under the stated assumptions, not measured silicon energy. |
| 6A — saturation | CPU/AKD1000 main and PMIC tests | [90 main runs](hardware/02_CPU_Esdegerlik_2026-12-07/rpi_check/main), [18 PMIC runs](hardware/02_CPU_Esdegerlik_2026-12-07/rpi_check/rails), [paired energy changes](validation/energy_changes.csv). The PMIC series is distinct from the early rail traces. |
| 6B — attached/removed sessions | D1 board sessions | [Attached runs](hardware/D1_board_sessions/Bagli), [removed runs](hardware/D1_board_sessions/Sokulu). Board state and session day are confounded. |
| 7 — 10 Hz periodic inference | 10_D1_10Hz; earlier rate tests | [Final paired windows](hardware/10_D1_10Hz_2026-12-11/windows.json), [final tables](hardware/10_D1_10Hz_2026-12-11/tables.json), [periodic-rate records](hardware/07_Enerji_D1_2026-12-10), [sensitivity records](hardware/08_Hassasiyet_D1). |
| 8 — curve-to-SoH timing | 04_E2E | [Timing summary](hardware/04_E2E_2026-12-09/summary.json), [timing records](hardware/04_E2E_2026-12-09/timings.json). |
| 9 — targeted startup trials | 06_Baslangic; E33D follow-up | [Trial results](hardware/06_Baslangic_2026-12-09/sonuclar.json), [six-model follow-up](hardware/recovered/E33D_flat_followup), [physical reports](hardware/recovered/E33D_physical). The targeted models are not a random sample. |
| 10 — prior estimators and networks | E34 V3, E29E2, E33D | [Refitted baseline cell-balanced summary](results/E34_V3_results/cell_balanced_summary.csv), [E29E2 selected metrics](results/E29E2_Followup/selected_metrics.csv), [converted-model metrics](results/E33D_Akida1_Native_Validation_v1_cpu_full/held_cell_results.csv). Previously published values follow their original protocols. |

The retained compatibility and conversion evidence also includes [E33B](results/E33B_Akida1_Parity_Repair_v1_cpu_pilot), [E33C](results/E33C_Akida1_Integer_Audit_v1_cpu_pilot), and [E33D](results/E33D_Akida1_Native_Validation_v1_cpu_full). The [three verification plots](figures/plots) cover the reference sensitivity (Table 3), measured energy/throughput/power (Table 6A), and startup reliability (Table 9). Their numerical inputs are recorded in [figure_data_manifest.json](figures/figure_data_manifest.json).

### Scoring and units

- The stored SoH values are fractions: multiply each run's RMSE by 100 to obtain percentage points. For cell-balanced summaries, average run errors over seeds within each test cell, then average the cell means without weighting by RPT count.
- The first-RPT exclusion removes `rpt=0` from scoring only; the reference curve remains available. The excluded records are not removed during training by these verification scripts.
- At saturation, total system energy in mJ per prediction is `1000 * active_w / rate`; incremental energy above idle uses `1000 * (active_w - idle_w) / rate`. Compare matched CPU SDK and AKD1000 configurations; do not treat AC or host PMIC values as accelerator-only energy.
- Startup mismatches use nonzero integer output differences or absolute fractional SoH error greater than `1e-5`. The offline records are not new reliability trials.

## 3. Reconfigure training notebooks

Download the three source datasets separately, and prepare the local research project as in [preprocessing](code/preprocessing/README.md). The notebook paths refer to that project, not the GitHub checkout alone. In Colab, set the project directory before running the experiment (or set `MANUAL_PROJECT_ROOT` in its setup cell):

```python
import os
os.environ["SNNSOH_PROJECT_ROOT"] = "/content/drive/MyDrive/my-battery-project"
```

Use an absolute path pointing to the directory containing `02_Veri/ara/e2/` and `04_Deneyler/`. All seven notebooks still use their original Colab setup and original experiment output layout. E33A–E33D additionally rely on the earlier E28C3 experiment and upstream manifests/checkpoints; E34 requires the original E29E2 and E33D runs and local baseline input files. These prerequisite artifacts are not all redistributed. Follow the existing notebook checks rather than bypassing missing files. See [E34 source instructions](code/baseline_E34/README.md).

## 4. Reconfigure hardware measurements

The five recovered Tapo-measurement scripts in `hardware/recovered/` now read their service endpoint and meter identity at runtime:

```bash
export SNNSOH_TAPO_URL="http://your-measurement-service/api/tapo"
export SNNSOH_TAPO_MAC="aa:bb:cc:dd:ee:ff"
export SNNSOH_TAPO_NAME="pi5-priz"
```

Replace the examples with your own meter/service values. The optional name defaults to the original logical name. These scripts expect a compatible Tapo logging service with its original response schema, the Raspberry Pi 5 test environment, the licensed Akida SDK and locally restored model input vectors; the code is not a standalone Tapo client. Other archived measurement scripts retain their original protocol and may require local setup of the sanitized service and meter placeholders. See [hardware requirements](hardware/README.md). Some protocols intentionally reboot or power-cycle a test device; inspect them before any hardware execution.

The original archived source fingerprints and updated packaged fingerprints are in [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv); the path-only changes are recorded in [SANITIZATION.csv](SANITIZATION.csv).

## 5. Limits

The offline checks validate saved metrics, predictions and converted-bundle fingerprints. They do not independently validate the omitted raw battery data, rerun all training, reproduce the exact manuscript layout, or repeat the physical measurements. The battery datasets, derived input arrays and encoded test vectors are not included. Consult [dataset attribution and terms](DATA_LICENSES.md) for the original sources and license status.
