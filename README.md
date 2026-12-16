# Data and code for: Structure-Based Prediction of Retention and Peak Shape for Multidimensional Preparative Separation

This archive accompanies a study of 101 laboratory-prepared alkaloids on ten chromatographic systems.
Column-specific retention models and peak-shape classifiers support single-column rankings and a
five-pair shortlist for preparative separation of a complex alkaloid mixture. The evaluation uses the
measured retention of 18 application compounds, simulated mixtures, and loading tests of four standards.

## Contents

| Directory | Contents |
|---|---|
| [data](data/) | Training and application compounds, descriptors, retention and peak-shape measurements, and raw Empower exports. See the [data dictionary](data/README.md). |
| [models](models/) | Ten frozen retention models, frozen peak-shape classifiers and saved validation predictions. |
| [code](code/) | Verification, plotting, model development, validation, real-sample analysis, scoring, simulation, interpretation and loading-test scripts. |
| [results/main_text](results/main_text/) | Table 1 and Figures 1–6, with their numerical or graphical source files. |
| [results/supporting_information](results/supporting_information/) | Tables S1–S16 and Figures S3–S8, with the [SI workbook](results/supporting_information/SI_tables.xlsx). |
| [results/detailed_outputs](results/detailed_outputs/) | Per-fold, per-draw and per-compound results and intermediate scientific inputs needed to reproduce the reported summaries. |

## Quick verification

Tested with CPython 3.9.23 on 64-bit Windows. From the repository root, install the pinned environment
and check the ten frozen-model predictions for 18 compounds, the seven-column A/B/C scores and
rankings, and the eight-column SILICA sensitivity. Absolute numeric tolerance is 1e-9. The check takes
about 30 seconds after installation. Load pickle files only from this archive.

**Windows PowerShell**

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B code/reproduce.py
~~~

**Linux and macOS**

~~~bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python -B code/reproduce.py
~~~

## Regenerate the figures

Install Arial (regular, italic and bold) for the figure labels and mathematical symbols.
Run `python -B code/make_figures.py` to render Figures 1–6 and S3–S8 into `rendered_figures/`.
The command uses the frozen panel CSVs and records their SHA-256 digests. Figures S1 and S2 are
experimental chromatograms in the Supporting Information. The TOC graphic is supplied as editable SVG,
PNG and TIFF in [Graphical_Abstract](results/main_text/Graphical_Abstract/).

## Rerun the analyses

Use a working copy for full analyses because some write to the detailed results directory. Activate the environment and run commands
from the repository root with the pinned interpreter. In PowerShell use `.\.venv\Scripts\Activate.ps1`.
On Linux or macOS use `source ./.venv/bin/activate`. Full validation and simulation jobs are independent
of the quick check. Runtimes depend on hardware, classifier choice, and the number of saved checkpoints.
The supplied batch launchers limit workers to four, with one numerical thread per worker.

| Analysis | Command | Seed | Approximate runtime |
|---|---|---:|---|
| Retention model development and validation | `python -B code/retention_models/qsrr_pipeline_v10_2.py --all` | 42 | Column-dependent. Candidate search and LOO require hours. |
| Retention nested CV, seven columns | `python -B code/validation/run_validation.py worker retention_nested_cv C18HCE` | 42 | Repeat for the seven analyzed columns. About 12.7 h combined on the study workstation. |
| Retention bootstrap and repeated fivefold CV | `python -B code/validation/run_validation.py worker retention_bootstrap_repeated_cv C18HCE` | 42 | Repeat for each column. C18HCE took about 29 s per bootstrap draw. The full workflow uses 100 bootstrap draws and ten fivefold repeats per column. |
| Peak-shape classifier fitting | `python -B code/peak_shape_classifiers/tf_shape_model_final_column_specific.py train --data data/tf_data_enhanced.csv --out-dir analysis_output/peak_shape` | 42 | Hardware-dependent. Use the deposited model configuration in models/peak_shape to match the frozen fit. |
| Peak-shape nested CV | `python -B code/validation/peak_shape_nested_cv.py --column HSCX` | 42 | About 46 min for HSCX. Then run code/validation/run_peak_shape_validation.py for the other nine columns, about 2 h on the study workstation. |
| Application retention errors | `python -B code/real_sample/application_errors.py` | None | Seconds. Uses frozen predictions and measured RT. |
| Matched retention and alternative peak-quality rules | `python -B code/real_sample/matched_retention_analysis.py` | None | Minutes including scoring and diagnostic figures. |
| Rule B and A/B/C ranking | `python -B code/scoring_and_ranking/rule_b_and_three_layers.py` | None | Seconds. |
| Rule S calibration and application (post hoc) | `python -B code/scoring_and_ranking/rule_s_calibration.py` | 20261201 | Minutes using deposited outer-fold probability summaries. |
| Outer weight sensitivity and manuscript panel tables | `python -B code/common/article_tables_and_panels.py` | None | Seconds using the archived model and sensitivity results. |
| Random simulated mixtures | `python -B code/simulated_mixtures/simulated_mixtures.py` | 20261130 | About 19 min with four workers. |
| Clustered mixtures and new-compound error sensitivity (post hoc) | `python -B code/simulated_mixtures/mixture_sensitivity.py` | 20261201 | About 20 min with four workers. |
| Shortlist rules (post hoc) | `python -B code/simulated_mixtures/shortlist_rules.py` | 20261201 | About 19 min with four workers. |
| Adding SILICA (post hoc) | `python -B code/scoring_and_ranking/silica_sensitivity.py` | 20261130 | About 15 min with four workers. |
| Descriptor interpretation and SHAP | `python -B code/validation/run_validation.py run shap` | 42 | Seconds to minutes per column. |
| Intercolumn retention correlations | `python -B code/interpretation/intercolumn_retention.py` | None | Seconds. |
| Injection loading and repeatability | `python -B code/loading_test/loading_test.py` | None | 5–10 s. Writes Table S15, Figure S3, the peak-level data and repeatability results. |
| SI workbook | `python -B code/common/supporting_tables.py` | None | Seconds. Assembles the workbook from the final CSVs. |

## Manuscript-to-artifact crosswalk

| Manuscript item | Code or method | Results |
|---|---|---|
| Table 1 | [article_tables_and_panels.py](code/common/article_tables_and_panels.py) | [Results](results/main_text/Table_1/) |
| Figure 1 | [workflow_figure.py](code/common/workflow_figure.py) | [Results](results/main_text/Figure_1/) |
| Figure 2 | [publication_plots.py](code/common/publication_plots.py) | [Results](results/main_text/Figure_2/) |
| Figure 3 | [publication_plots.py](code/common/publication_plots.py) | [Results](results/main_text/Figure_3/) |
| Figure 4 | [publication_plots.py](code/common/publication_plots.py) | [Results](results/main_text/Figure_4/) |
| Figure 5 | [descriptor_figure.py](code/interpretation/descriptor_figure.py) | [Results](results/main_text/Figure_5/) |
| Figure 6 | [publication_plots.py](code/common/publication_plots.py) | [Results](results/main_text/Figure_6/) |
| Table S1 | Experimental; no code | [Table S1](results/supporting_information/Table_S1/) |
| Table S2 | [supporting_tables.py](code/common/supporting_tables.py) | [Table S2](results/supporting_information/Table_S2/) |
| Table S3 | [article_tables_and_panels.py](code/common/article_tables_and_panels.py) · [supporting_tables.py](code/common/supporting_tables.py) | [Table S3](results/supporting_information/Table_S3/) |
| Table S4 | [peak_shape_nested_cv.py](code/validation/peak_shape_nested_cv.py) · [validation_summaries.py](code/validation/validation_summaries.py) · [supporting_tables.py](code/common/supporting_tables.py) | [Table S4](results/supporting_information/Table_S4/) |
| Table S5 | [rule_s_calibration.py](code/scoring_and_ranking/rule_s_calibration.py) · [supporting_tables.py](code/common/supporting_tables.py) | [Table S5](results/supporting_information/Table_S5/) |
| Table S6 | [supporting_tables.py](code/common/supporting_tables.py) | [Table S6](results/supporting_information/Table_S6/) |
| Table S7 | [simulated_mixtures.py](code/simulated_mixtures/simulated_mixtures.py) · [mixture_sensitivity.py](code/simulated_mixtures/mixture_sensitivity.py) · [supporting_tables.py](code/common/supporting_tables.py) | [Table S7](results/supporting_information/Table_S7/) |
| Table S8 | [shortlist_rules.py](code/simulated_mixtures/shortlist_rules.py) | [Table S8](results/supporting_information/Table_S8/) |
| Table S9 | [application_errors.py](code/real_sample/application_errors.py) | [Table S9](results/supporting_information/Table_S9/) |
| Table S10 | [rule_s_calibration.py](code/scoring_and_ranking/rule_s_calibration.py) · [supporting_tables.py](code/common/supporting_tables.py) | [Table S10](results/supporting_information/Table_S10/) |
| Table S11 | [rule_b_and_three_layers.py](code/scoring_and_ranking/rule_b_and_three_layers.py) · [rule_s_calibration.py](code/scoring_and_ranking/rule_s_calibration.py) · [supporting_tables.py](code/common/supporting_tables.py) | [Table S11](results/supporting_information/Table_S11/) |
| Table S12 | [rule_b_and_three_layers.py](code/scoring_and_ranking/rule_b_and_three_layers.py) · [rule_s_calibration.py](code/scoring_and_ranking/rule_s_calibration.py) · [supporting_tables.py](code/common/supporting_tables.py) | [Table S12](results/supporting_information/Table_S12/) |
| Table S13 | [article_tables_and_panels.py](code/common/article_tables_and_panels.py) | [Table S13](results/supporting_information/Table_S13/) |
| Table S14 | [supporting_tables.py](code/common/supporting_tables.py) | [Table S14](results/supporting_information/Table_S14/) |
| Table S15 | [loading_test.py](code/loading_test/loading_test.py) | [Table S15](results/supporting_information/Table_S15/) |
| Table S16 | [silica_sensitivity.py](code/scoring_and_ranking/silica_sensitivity.py) | [Table S16](results/supporting_information/Table_S16/) |
| Figure S1 | Experimental; no code | Supporting Information chromatograms |
| Figure S2 | Experimental; no code | Supporting Information chromatograms |
| Figure S3 | [loading_test.py](code/loading_test/loading_test.py) | [Figure S3](results/supporting_information/Figure_S3/) |
| Figure S4 | [make_figures.py](code/make_figures.py) | [Figure S4](results/supporting_information/Figure_S4/) |
| Figure S5 | [make_figures.py](code/make_figures.py) | [Figure S5](results/supporting_information/Figure_S5/) |
| Figure S6 | [make_figures.py](code/make_figures.py) | [Figure S6](results/supporting_information/Figure_S6/) |
| Figure S7 | [make_figures.py](code/make_figures.py) | [Figure S7](results/supporting_information/Figure_S7/) |
| Figure S8 | [make_figures.py](code/make_figures.py) | [Figure S8](results/supporting_information/Figure_S8/) |

## Licenses

The [MIT License](LICENSE) applies to code in code/. [CC BY 4.0](LICENSE-DATA) applies to data, models and results in data/, models/ and results/. Dependency packages are separately licensed. Their terms remain applicable and are listed in [dependency_licenses.csv](code/common/dependency_licenses.csv).

## Citation

Cite *Structure-Based Prediction of Retention and Peak Shape for Multidimensional Preparative Separation* and the accompanying data and code.

The code and data are maintained in the [GitHub repository](https://github.com/Lydia77git/alkaloid-qsrr-retention-peak-shape).

An archived release with a DOI will be added upon publication.
