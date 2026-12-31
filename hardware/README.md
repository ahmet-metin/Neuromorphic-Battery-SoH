# Hardware records

Original paths within each archive are preserved where possible. Directory names reflect the source experiments. All measurements retained here are saved experimental outputs, not newly simulated data.

- 01_Pilot_Envanter: initial pilot inventory and verification scripts.
- 02_CPU_Esdegerlik: main saturation (90 runs) and PMIC (18 runs), per-run results/telemetry/trace, twelve pilot model instances (6 FP32 and 6 integer).
- 04_E2E: timing records and original processing scripts; raw V–Q source curves omitted.
- 05_Kaynak: mapping and resource records.
- 06_Baslangic: 246 targeted startup trials, selected model bundles and per-trial outputs.
- 07_Enerji_D1 and 08_Hassasiyet_D1: periodic-rate experiments and background variation.
- 10_D1_10Hz: final four-model 10 Hz experiment and paired windows; replaces preliminary confirmation folder 09.
- D1_board_sessions: 40 runs, 20 per configuration; session day and board state are confounded.

Raspberry Pi 5, Akida AKD1000, Tapo P115 AC wall meter and Pi PMIC rails are different measurement boundaries. CPU SDK (mode=akida) and physical accelerator (mode=chip) use the same converted models. The host's FP32 ANN and LIF network use mode=torch. The recurrent LIF-SNN is not executed on the AKD1000. Do not interpret operation-count energy estimates as physical silicon measurements. Do not run hardware control scripts without understanding their dependencies and effects (some startup scripts intentionally restart applications or reboot the test device).

## Held-cell model files

`model_bundles/D*/outer*_seed*/v1_qml_*_QAT/` contains 180 original bundles (two architectures, five training runs per held-out cell). Each includes the converted FBZ, encoder configuration, encoder code and original SHA-256 manifest. The held-cell encoded input vectors are not distributed. `validation/verify_bundles.py` checks retained files against original hashes and saved physical reports.

`recovered/` retains the December 7 physical verification records and original scripts: E33D full (180 reports plus model-loading/diagnostic logs), targeted FLAT follow-up (120 checks), early rail measurement files (180 traces) and E33C/D pilot records. The early rail traces are separate from the final 18-run PMIC comparison; they must not be combined as one measurement series.

A replay requires a Raspberry Pi 5 or another supported host with a physical Akida 1.0 AKD1000, the licensed Akida SDK (the measured setup used version 2.19.3), NumPy and an explicitly selected device. Listing devices does not run a model:

```bash
python hardware/recovered/E33D_physical/akd1000_e33d_run.py --list-devices
```

Example of diagnostic replay of a held-cell evaluation candidate, after restoring the locally prepared original `hardware_vectors.npz` into its bundle and verifying its manifest hash (adjust the device index):

```bash
python hardware/recovered/E33D_physical/akd1000_e33d_run.py hardware/model_bundles/D1/outer00_seed0/v1_qml_flat_QAT --device-index 0 --diagnostic --output replay.json
```

Evaluation candidates are not production-ready models. The replay should be run only on a compatible test system; the first-output discrepancies and warm-up/reference-check protocol described in the paper still apply. The offline verification does not execute the physical device or repeat power measurements.
