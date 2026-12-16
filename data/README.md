# Data dictionary

The model inputs retain their original column names. Numeric blanks represent missing observations.

| File | Fields and units |
|---|---|
| training_compounds.csv | compound_id, English name, molecular formula including charge where applicable, SMILES, CAS, reaxys_id, mz (m/z, author-reported), and MW (author-reported). |
| training_measurements.csv | Training compound ID, column, retention time in minutes, and the dimensionless USP tailing factor. |
| RT_data.csv | Training ID (NO.QSRR), ten RT columns in minutes, and 208 retention descriptors in their native RDKit units. |
| tf_data_enhanced.csv | Training ID, SMILES, ten dimensionless Tf columns, and enhanced peak-shape descriptors in native units. |
| application_compounds.csv | Application compound ID, English name, formula, SMILES, CAS, and peak-area fraction. |
| real_sample_area.csv | Compound registry. Adduct is ion notation. The two mz fields are measured and calculated mass-to-charge ratios. Mass error is in ppm. Area is a fraction. |
| RT_descriptors_final.csv | Modeling-compatible application input with ID, structure, area, RT (min), and retention descriptors. RT Xamide is the stored alias of RT XAmide. |
| real_sample_enhanced.csv | Application ID, structure, peak area, and enhanced peak-shape descriptors. |
| real_pred_vs_meas.csv | Application ID and full-precision predicted and measured RT (min) by column. |
| measured_matrix.csv | Column and application ID, predicted and measured RT (min), status fields, coeluting IDs, measured USP Tf, Tf usability, and notes. Measurement status is measured or not_detected. |
| real_sample_compound_structure_risk.csv | Compound ID and row index, area weight and its source, column identity and group, raw classifier probability, severity, structural risk and its weighted contribution, classifier type and confidence. Scores are dimensionless. |
| real_sample_column_structure_risk_ranking.csv | Column and group, area-weighted probability and risk, severity and reliability factors, and group rank. Scores are dimensionless. |
| mechanism_RT_data.csv | Frozen interpretation input with compound ID, RT (min), and descriptors in their native units. |

No CAS number assigned; Reaxys ID given where available. N47 has a Reaxys ID and no assigned name.
For D11, CAS refers to the iodide salt. The deposited SMILES and C21H24NO4+ formula represent the cation.

In peak-shape model metadata, comparison_group identifies the HILIC or non_HILIC reference group.
injection_volume_uL refers to the calibration mixture (1 µL for HILIC and 3 µL for non-HILIC).
Application risk tables carry this field from the frozen model as reference metadata.
The application mixture injections were 1 µL on HILIC and 5 µL on non-HILIC.

## Loading test

The original Empower exports are in [loading_test/raw](loading_test/raw/).
Their SHA-256 digests are in the [loading-test audit](../results/detailed_outputs/loading_test/loading_test_audit.json).

In [loading_test_peaks.csv](loading_test/loading_test_peaks.csv), file and sample_name identify the export
and injection. run_date uses YYMMDD, system is the column ID, compound is the standard ID, injection_uL
is volume in µL and injection_no is the replicate number. on_column_mass_ug is in µg, calculated as volume
times 8.1 mg/mL for X9 or 10 mg/mL for the other standards. RT_min and W50_min (width at half height)
are in minutes. area is the instrument-reported integrated area, height_AU is the export's Height
divided by 10⁶, and USP_tailing is dimensionless. int_type and peak_codes are the raw Empower flags.
Injections with no peaks retain their injection identifiers and blank peak fields.
