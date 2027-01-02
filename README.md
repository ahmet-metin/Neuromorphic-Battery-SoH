# Neuromorphic battery state-of-health estimation

Research code and experimental records for **System-level energy and latency measurements of neuromorphic battery state-of-health estimation**.

Talha Koruk, Ahmet Metin, Turgay Tugay Bilgin  
Department of Computer Engineering, Bursa Technical University

The study compares battery state-of-health (SoH) estimators using initial incremental capacity (IC) curves as cell-specific references. It evaluates software ANN/LIF-SNN models and two quantized CNN architectures (FLAT and GAP) on the Akida AKD1000. The experiments use 865 reference performance tests from 18 lithium-ion cells in three cohorts. Power and timing comparisons use the Raspberry Pi 5 host and physical AKD1000 with identical integer models.

## Contents

| Directory | Description |
| --- | --- |
| [data](data/README.md) | Dataset links, cell selection and local preparation instructions |
| [code/preprocessing](code/preprocessing/README.md) | Original dataset readers and IC feature generation |
| [code/notebooks](code/notebooks) | Training, quantization, conversion and comparison notebooks |
| [code/baseline_E34](code/baseline_E34) | MAW-GME and other baseline comparison code |
| [results](results/README.md) | Saved metrics and held-cell predictions |
| [hardware](hardware/README.md) | Model bundles, physical verification, power traces and timing records |
| [validation](validation/README.md) | Scripts for checking reported numerical results |
| [figures](figures/README.md) | Numerical plotting data and independent verification figures |

## Datasets

The original battery datasets are not redistributed through this repository. Download them from their original sources:

| Cohort | Dataset | Cells | Records |
| --- | --- | ---: | ---: |
| D1 (NMC) | [University of Michigan pouch cell voltage and expansion cyclic aging dataset](https://doi.org/10.7302/7TW1-KC35) | 5 | 58 |
| D2 (LCO/NCO) | [Oxford Battery Degradation Dataset 1](https://doi.org/10.5287/bodleian:KO2kdmYGg) | 8 | 519 |
| D3 (LFP) | [UConn-ISU-ILCC LFP/Gr Battery Aging Dataset](https://digitalcommons.lib.uconn.edu/reil_datasets/1/) | 5 | 288 |

Raw charge records, derived IC arrays, baseline feature tables and encoded battery input vectors must be prepared locally. See [data preparation](data/README.md). The saved experimental results retain normalized observed SoH and model predictions so the reported errors can be independently recalculated.

The [dataset attribution and terms](DATA_LICENSES.md) identify the original sources, the Oxford Open Database License (ODbL 1.0), UConn CC BY 4.0 and the Michigan source-license verification status. The terms of the original datasets are separate from those of the authors' code and models.

## Recalculate the reported results

Python 3.10 or later is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python validation/run_checks.py
```

The checks run on an ordinary CPU without training models or using the Akida SDK. They recalculate cell-balanced RMSE, the first-RPT exclusion analysis, energy and timing comparisons, and startup statistics from the retained results. The checks also compare all 180 converted model files with their original hardware report fingerprints and validate their saved prediction counts (test vectors are not included).

To reproduce the uncertainty analysis of the six matched CPU--AKD1000 energy comparisons (five runs per condition):

```bash
python -m pip install scipy
python validation/energy_uncertainty.py
```

The [verification script](validation/energy_uncertainty.py) reads the original 90 saturation-run records, selects the 60 matched-model runs and calculates Welch intervals on log-energy values and common-offset and differential-gain sensitivity. The [results CSV](validation/energy_uncertainty.csv) includes total and idle-subtracted energy intervals. The intervals quantify repeatability, not a complete calibrated uncertainty budget.

To rebuild the numerical plotting data and verification plots:

```bash
python figures/build_figure_data.py
python figures/plot_results.py
```

## Selected results

### Effect of the initial IC reference

![Reference gains and first-RPT sensitivity](figures/plots/reference_sensitivity.png)

Cell-specific reference gains persist after excluding the first RPT from scoring. [PDF](figures/plots/reference_sensitivity.pdf)

### System-level energy comparison

![CPU and AKD1000 changes in active power, throughput and total energy](figures/plots/energy_power_throughput.png)

Lower active power does not necessarily reduce total energy per prediction when throughput falls. [PDF](figures/plots/energy_power_throughput.pdf)

### Startup reliability

![First and second prediction mismatch rates in targeted startup trials](figures/plots/startup.png)

The startup experiment distinguishes the first prediction from subsequent reference-checked outputs for the targeted models. [PDF](figures/plots/startup.pdf)

## Reproduce experiments

The [reproducibility guide](REPRODUCIBILITY.md) maps manuscript tables to saved experiments and explains the configurable project and hardware paths.

The original experiment notebooks retain the original experiment IDs and their source code. Start with the dataset preparation instructions, then use the E29E2 and E29D2 notebooks for the software comparisons and the E33A–E33D notebooks for conversion and Akida validation. The E34 V3 notebook and archived source package contain the refitted baselines.

The original environment and directory conventions are documented in the corresponding files. Full retraining from the original charge records has not been rerun in the verification environment. The 180 converted AKD1000 model files and encoder configurations are included, without their held-cell input vectors; floating-point checkpoints and the complete set of Akida 2.0 model files are not included. See the hardware instructions for requirements and a replay example.

## Citation and access

Use the author and title information in [CITATION.cff](CITATION.cff). The manuscript is under preparation for submission; no publication DOI or repository DOI has been assigned to this version. Source dataset links and preparation details are provided above.

This repository provides the research artifacts for numerical verification. The [release checklist](PUBLICATION_CHECKLIST.md) records the remaining publication and licensing checks.
