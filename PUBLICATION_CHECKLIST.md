# Release checklist

Completed:
- [x] Original IC preparation entrypoint and links to source datasets; all prepared feature archives and battery input vectors excluded.
- [x] Complete per-record predictions needed for the reported first-RPT sensitivity comparisons.
- [x] 180 original converted model files, encoder configurations and corresponding physical reports (no battery input vectors).
- [x] Offline result, prediction and model-bundle checks.
- [x] Numeric figure manifest and independent plotting scripts.

Remaining considerations:
- [ ] All authors approve the repository contents, attribution, and code/model license.
- [x] Document Oxford and UConn source licenses, attribution and prediction-data terms; original raw data and feature arrays are excluded.
- [ ] Confirm the primary Michigan license and application of dataset terms to derived prediction records.
- [ ] Review the [BrainChip EULA](https://doc.brainchipinc.com/license.html), applicable academic agreement, and written permission for publication of software benchmark/test results and sharing of any proprietary model artifacts. The SDK is not distributed.
- [ ] If a full training reproduction is required, add the original complete checkpoint collections and rerun training from the source data; the offline tests do not certify retraining.
- [ ] Review the final article plotting sources where exact manuscript figure regeneration is required. Independent verification plots are provided instead.
- [ ] Publish the approved repository, archive a tagged release on Zenodo if desired, and insert only the actual public URL/DOI into the manuscript data availability statement.

No blanket code or model license is granted; source data terms are separate. The manuscript and coauthor correspondence are not included.
