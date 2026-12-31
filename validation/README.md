# Numerical verification

Run from the repository root:

```bash
python validation/run_checks.py
```

| Script | Scope | Output |
| --- | --- | --- |
| `audit_results.py` | Saved aggregate metrics, energy/timing, startup and baseline comparisons | `checks.csv`, `energy_changes.csv` |
| `verify_predictions.py` | 841 runs, 41,445 per-RPT predictions, first-RPT exclusion, all physical reports and targeted FLAT follow-up | `prediction_checks.csv`, `prediction_run_metrics.csv`, `first_rpt_summary.csv`, `reference_gains.csv`, `reference_by_cell.csv`, `physical_model_summary.csv` |
| `verify_bundles.py` | 180 retained model bundles, SHA-256 and prediction-count checks | `bundle_checks.csv` |

All three scripts use only the Python standard library. Target consistency is checked across saved predictions, not against the omitted raw datasets. Original input-vector hashes remain in bundle manifests; the vectors are not distributed and their numerical parity cannot be tested offline. None of the scripts retrain models, use the accelerator or claim new experimental measurements. Each exits nonzero on a failed check. The rounded manuscript targets use explicit tolerances. Run-level RMSE comparisons use the reported saved metrics and reconstructed per-RPT errors.

The original source paths and packaged SHA-256 fingerprints are recorded in `SOURCE_MANIFEST.csv`. For prediction files, the fingerprint describes the retrieved CSV text export. `SHA256SUMS.txt` describes the delivered files.
