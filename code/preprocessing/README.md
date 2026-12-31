# IC preparation

Original scripts are organized as in the research project:

- `01_Fizibilite/veri_okuyucu.py`: read the three original datasets.
- `01_Fizibilite/uconn_ref_cikar.py`: extract reference charge/discharge records from the UConn RPT archive.
- `02_Kodlayici/seviye_gecis.py`: voltage-level crossing and charge-event encoding.
- `03_Modeller/veri_hazirla.py`: generate the nine IC/mask archives.

The scripts resolve files relative to the original project layout. To regenerate features, create a working directory outside this repository, copy the three source subdirectories into its `03_Kod/` directory, and arrange the source downloads as follows:

```
project/
    03_Kod/
        01_Fizibilite/
        02_Kodlayici/
        03_Modeller/
    02_Veri/
        ham/
            uofm/data.zip
            oxford/Oxford_Battery_Degradation_Dataset_1.mat
            uconn_lfp/rpt_data.zip
```

From that working directory, install the original preprocessing dependencies as appropriate (see the archived `requirements.txt`), then:

```bash
python 03_Kod/01_Fizibilite/uconn_ref_cikar.py
python 03_Kod/03_Modeller/veri_hazirla.py
```

The output is written to `02_Veri/ara/e2/`; the prepared arrays are not distributed in this repository. The input and output locations above come from the original source code. Raw-data regeneration and training were not executed during the offline results verification.
