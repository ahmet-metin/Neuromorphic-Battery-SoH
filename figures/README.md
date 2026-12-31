# Verification plots

Run the validation scripts first, then:

```bash
python figures/build_figure_data.py
python figures/plot_results.py
```

`figure_data_manifest.json` consolidates values from saved predictions, device reports, and timing logs. `plots/` contains independently generated reference-sensitivity, energy/throughput and startup plots (PDF and PNG). These are numerical verification plots, not the final typeset manuscript figures. The historical JPS plotting workflow depended on a different manifest and was left out of this version.
