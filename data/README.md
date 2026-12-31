# Battery datasets

The experiments use three publicly accessible sources. The raw archives should be downloaded from their original repositories, not from this repository.

| Cohort | Original dataset | Cells | RPTs | Diagnostic window |
| --- | --- | --- | ---: | --- |
| D1 (NMC) | [University of Michigan pouch cell voltage and expansion cyclic aging dataset](https://doi.org/10.7302/7TW1-KC35) | 01, 03, 10, 11, 12 | 58 | 3.50–4.00 V |
| D2 (LCO/NCO) | [Oxford Battery Degradation Dataset 1](https://doi.org/10.5287/bodleian:KO2kdmYGg) | 1–8 | 519 | 3.70–4.00 V |
| D3 (LFP) | [UConn-ISU-ILCC LFP/Gr Battery Aging Dataset](https://digitalcommons.lib.uconn.edu/reil_datasets/1/) | 51–55 | 288 | 3.20–3.426 V |

## Prepared features

The original preprocessing scripts generate nine local NumPy archives (three diagnostic voltage windows per cohort). These archives are not distributed. In each generated file:

- `c`: incremental capacity curve (Ah/V), one row per RPT;
- `maske`: observed-bin mask;
- `soh`: fractional SoH relative to the first RPT;
- `cevrim`, `hucre`, `rpt`: cycle, cell identifier, and RPT index;
- `n_v`, `n_q`: voltage and charge event counts.

The medium-window dimensions are 58 × 250 (D1), 519 × 150 (D2), and 288 × 113 (D3). The original scripts used to generate these arrays are in `code/preprocessing/`.

## Source terms

- D1: the University of Michigan [Battery Control Group](https://batterycontrolgroup.engin.umich.edu/software-data) identifies P. Mohtat, J. B. Siegel, A. G. Stefanopoulou and S. Lee as dataset authors. The exact redistribution license could not be confirmed from the repository record; check it before public release.
- D2: the [Oxford University Research Archive record](https://ora.ox.ac.uk/objects/uuid%3A03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac) lists Howey and Birkl (2017) and the ODC Open Database License (ODbL). Review its attribution and redistribution requirements for derived databases.
- D3: the [source record](https://digitalcommons.lib.uconn.edu/reil_datasets/1/) identifies CC BY 4.0. Cite Nowacki et al., *Journal of Power Sources* 628, 235813 (2025), [doi:10.1016/j.jpowsour.2024.235813](https://doi.org/10.1016/j.jpowsour.2024.235813).

No raw datasets, prepared IC arrays, E34 input feature tables or encoded battery input vectors are distributed. Per-run prediction results retain the target and estimated SoH values required for scoring. Review their redistribution terms before public release. Original dataset licenses are independent of the license for the authors' code.
