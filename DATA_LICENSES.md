# Dataset attribution and reuse

The original battery data archives, raw charge curves, prepared IC arrays, baseline input tables and encoded model input vectors are not redistributed. Obtain them directly from the original repositories. The saved prediction CSVs retain normalized measured SoH targets and model predictions for numerical verification (865 unique records, 41,445 prediction rows). The source-derived target values are not unmodified raw charge records.

| Cohort | Original dataset | Source license |
| --- | --- | --- |
| D1 | P. Mohtat, J. B. Siegel, A. G. Stefanopoulou and S. Lee, *UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset*, [DOI: 10.7302/7TW1-KC35](https://doi.org/10.7302/7TW1-KC35) | The [Battery Control Group](https://batterycontrolgroup.engin.umich.edu/software-data) identifies the original dataset. A [secondary catalog](https://bsebench.org/dataset/mohtat_2021/) reports CC BY 4.0; the primary license record could not be independently verified. Consult the source before redistribution. |
| D2 | D. Howey and C. Birkl (2017), *Oxford Battery Degradation Dataset 1*, University of Oxford. [DOI: 10.5287/bodleian:KO2kdmYGg](https://doi.org/10.5287/bodleian:KO2kdmYGg) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), as identified in the [Oxford University Research Archive](https://ora.ox.ac.uk/objects/uuid%3A03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac). |
| D3 | B. Nowacki, J. Ramamurthy, A. Thelen, C. Tischer, C. L. Pint and C. Hu, [UConn-ISU-ILCC LFP/Gr Battery Aging Dataset](https://digitalcommons.lib.uconn.edu/reil_datasets/1/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Associated paper: *Rapid estimation of lithium-ion battery capacity and resistances from short duration current pulses*, Journal of Power Sources 628, 235813 (2025), [DOI: 10.1016/j.jpowsour.2024.235813](https://doi.org/10.1016/j.jpowsour.2024.235813). |

## Prediction records

The experiments select cells and diagnostic records and normalize SoH relative to the initial RPT; model outputs and other metrics are calculated in this study. The D2 prediction records contain information derived from the Oxford Battery Degradation Dataset 1, made available under the ODbL. To the extent that the D2-derived subset of the prediction tables constitutes a derivative database, that subset is supplied under the ODbL, with its attribution, share-alike and access requirements. It can be extracted via the dataset column or the D2 subdirectories. The source data and preprocessing and experiment code document the transformations. The source-derived D3 content is credited under CC BY 4.0, with selection and normalization as modifications.

These source-data terms do not grant a blanket license to the authors' code, trained models or third-party software. See [data preparation](data/README.md) and [experiment results](results/README.md).

## Akida software

The BrainChip Akida SDK is not included. The study uses separately installed Akida software and retained author-trained model files and experimental outputs. The [BrainChip Software End User License Agreement](https://doc.brainchipinc.com/license.html) governs the SDK and contains restrictions concerning publication of software benchmark or test results. The applicable research agreement and any required written permission for publishing such results or distributing specific model artifacts should be verified with BrainChip.
