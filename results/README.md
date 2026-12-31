# Experiment results

- E29E2: five input designs, four backends, five training runs per held-out cell (1,800 saved metric rows).
- E29D2: cycle-only and training-mean controls.
- E33B/C: Akida 1.0 compatibility and integer checks.
- E33D: 180 held-cell models, FLAT and GAP, software mapping results. Physical run records are stored separately in `hardware/recovered/E33D_physical/`.
- E34 V3: refitted baseline comparisons.

## Test predictions

`predictions/raw/` preserves 841 per-run CSV exports, grouped by experiment, dataset, fold, seed and model. `predictions/predictions.csv` combines these 41,445 rows without averaging or rounding.

E29E2 includes the four fixed IC/reference comparisons and the validation-selected ANN, LIF-SNN, PTQ and QAT runs (661 unique runs after removing overlaps). E33D includes all 180 FLAT/GAP runs (8,650 predictions). Other E29E2 designs are retained as aggregate metrics, not as individual prediction files.

For software predictions, use `soh_pred`. For quantized models, `float_soh`, `quant_soh`, and `akida_soh` distinguish the floating-point, quantized and converted outputs. In E33D, `akida_soh` is the software reference for the converted Akida 1.0 model, not an independent physical measurement. The original physical reports and test bundle hashes provide the separate hardware verification evidence.

All SoH columns are fractions. RMSE and MAE are reported in percentage points in the paper. `validation_selected` indicates a model selected by validation error, not test error. The first-RPT analysis excludes `rpt=0` during scoring only.
