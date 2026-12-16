# Manuscript use: Shared publication and analysis support.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
"""Build the SI workbook or regenerate supplementary analysis tables."""

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

import paths as common
import argparse
import csv
from pathlib import Path
import re
import pandas as pd
from openpyxl import Workbook

from article_tables_and_panels import OUT, VALUES, ROOT, RESULTS, SIMULATION, SENSITIVITY, SHORTLIST, SI, read, write

TABLES = ROOT / "results/supporting_information"


def build_workbook(destination):
    """Bundle the final CSVs into sheets without coercing rounded or mixed cells."""
    workbook = Workbook(write_only=True)
    for number in range(1, 17):
        for file in sorted((TABLES / f"Table_S{number}").glob("*.csv")):
            name = re.match(r"Table_S\d+[A-Z]?", file.stem)[0].replace("_", " ")
            sheet = workbook.create_sheet(name)
            with file.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.reader(stream):
                    sheet.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(destination)



def sample_tables():
    identities=read(ROOT / "data/real_sample_area.csv")
    assert len(identities)==18 and identities.compound_id.is_unique
    s1=identities[["compound_id","name","formula","CAS","SMILES","Area"]].rename(columns={
        "compound_id":"Compound ID","name":"Name","formula":"Molecular formula","Area":"Peak area fraction"})
    predicted=read(ROOT / "data/real_pred_vs_meas.csv").set_index("compound_id",verify_integrity=True)
    matrix=read(ROOT / "data/measured_matrix.csv")
    for col, rows in matrix.groupby("column"):
        ids=rows.compound_id
        matrix.loc[rows.index,"RT_pred"]=predicted.loc[ids,f"RT {col}_pred"].to_numpy()
        assert rows.RT_measured.reset_index(drop=True).equals(predicted.loc[ids,f"RT {col}_actual"].reset_index(drop=True))
    assert matrix.status.value_counts().to_dict()=={"measured":127,"not_detected":53}
    s2=matrix[["column","compound_id","RT_pred","RT_measured","status"]].rename(columns={
        "column":"Column","compound_id":"Compound ID","RT_pred":"Predicted RT (min)","RT_measured":"Measured RT (min)",
        "status":"Measurement status"})
    return s1,s2


def shape_metrics():
    summary=read(RESULTS/"peak_shape_nested_cv/shape_nested_cv.csv")
    repeats=read(RESULTS/"peak_shape_nested_cv/shape_nested_cv_pooled_repeats.csv")
    long=repeats.pivot(index="column",columns=["evaluation","repeat"],
                       values=["n","n_high","base_rate","AP","macro_F1","ROC_AUC","balanced_accuracy"])
    long.columns=[f"pooled_{scope}_{value}_repeat_{n}" for value,scope,n in long.columns]
    return summary.merge(long.reset_index(),on="column",validate="one_to_one")


ERROR={"main":"LOO / holdout","amplified":"All-compound error amplification",
       "new_amplified":"New-compound error amplification","nested":"Nested RETENTION_NESTED predictions"}
LABEL={"TOSS_rank_rho":"TOSS rank Spearman rho","TOSS_top5_hit":"TOSS top-five hit rate",
       "Integrated2D_B_rank_rho":"Integrated2D_B rank Spearman rho","Integrated2D_B_top5_hit":"Integrated2D_B top-five hit rate",
       "CSS_rank_rho":"CSS rank Spearman rho","CSS_top2_hit":"CSS top-two hit rate"}
VARIANTS={"a":"Original probability-weighted structural risk","b":"Severity only",
          "c":"Probability rescaled to common baseline"}


def pseudo_table():
    frames=[]
    for path, round_id in [(SIMULATION,"simulated_mixtures"),(SENSITIVITY,"mixture_sensitivity")]:
        r6=round_id=="simulated_mixtures"
        score=read(path/("pseudo_summary.csv" if r6 else "new_pseudo_summary.csv"))
        orth=read(path/("pseudo_orthogonality_bands.csv" if r6 else "new_pseudo_orthogonality_bands.csv"))
        if r6:
            score["sampling"]="random"
            orth["sampling"]="random"
        score["metric"]=score.metric.map(LABEL)
        orth["metric"]="Absolute intercolumn Spearman rho difference"
        data=pd.concat([score,orth],ignore_index=True).assign(Source=round_id, seed=20261130 if r6 else 20261201)
        data["Interpretation"]="Post hoc sensitivity" if not r6 else "Descriptive"
        prespecified=(r6 & data.n.eq(18) & data.method.isin(["main","amplified"])
                      & data.metric.isin([LABEL[x] for x in ("TOSS_rank_rho","TOSS_top5_hit","CSS_rank_rho","CSS_top2_hit")]))
        data.loc[prespecified,"Interpretation"]="Prespecified decision"
        frames.append(data)
    needs=pd.DataFrame({"sampling":["clustered"]*2,"method":["amplified"]*2,"n":[10,18],
                        "Interpretation":["Not evaluated"]*2})
    result=pd.concat([*frames,needs],ignore_index=True)
    result.method=result.method.map(ERROR)
    return result.rename(columns={"sampling":"Sampling","method":"Error basis","n":"Sample size","metric":"Metric"})


def order_alternative_peak_quality_table(frame, main_text):
    """Add the primary Rule S rank and group the variants by system."""
    main_ranks = main_text.set_index("Column", verify_integrity=True)["rank_scheme_S_A"].astype(int)
    variant_a_ranks = frame.loc[frame.Variant.eq("a")].set_index("Column", verify_integrity=True)["Rank"].astype(int)
    assert set(main_ranks) == set(range(1, 8))
    assert set(main_ranks.index).issubset(variant_a_ranks.index)

    hilic_ranks = variant_a_ranks.drop(main_ranks.index)
    assert set(hilic_ranks.index) == {"SILICA", "XAmide", "CYS"}
    order = [*main_ranks.sort_values().index, *hilic_ranks.sort_values().index]
    order_index = {column: index for index, column in enumerate(order)}
    ordered = (
        frame.assign(_column_order=frame.Column.map(order_index))
        .sort_values(["_column_order", "Variant"], kind="stable")
        .drop(columns="_column_order")
        .reset_index(drop=True)
    )
    ordered.insert(1, "Rank, main text", ordered.Column.map(main_ranks.astype(str)).fillna("\u2014"))
    return ordered


def alternative_peak_quality_table():
    """Extract the ten systems and three single-column ranking variants for Table S6."""
    source = RESULTS / "alternative_peak_quality/variants_single.csv"
    columns = {
        "Column": "Column", "variant": "Variant", "rank": "Rank",
        "peak_quality_score": "PQS", "ICRS": "ICRS",
    }
    frame = read(source)[list(columns)].rename(columns=columns)
    assert len(frame) == 30 and frame.Column.nunique() == 10 and frame.Variant.nunique() == 3
    return order_alternative_peak_quality_table(frame, read(VALUES / "application_single_three_layers.csv"))


def pair_RT():
    frames=[]
    for a,b,path in [("C8CE","FC8HL",SENSITIVITY/"c8ce_fc8hl_compound_rt.csv"),
                     ("C18HCE","FC8HL",RESULTS/"matched_retention/c18hce_fc8hl_compound_rt.csv")]:
        data=read(path)
        ren={"compound_id":"Compound ID","Area":"Peak area fraction","in_matched_pair":"Matched pair"}
        for i,col in enumerate((a,b),1):
            ren.update({f"{col}_RT_pred":f"Column {i} predicted RT (min)",
                        f"{col}_RT_measured":f"Column {i} measured RT (min)",f"{col}_status":f"Column {i} status"})
        data=data.rename(columns=ren)
        data.insert(0,"Column 2",b)
        data.insert(0,"Column 1",a)
        frames.append(data)
    return pd.concat(frames,ignore_index=True)


def main():
    s1,s2=sample_tables()
    tables={
        "Table_S2A_application_compounds":s1, "Table_S2B_application_RT":s2,
        "Table_S3_RT_model_validation":read(ROOT/"results/main_text/Table_1/RT_model_performance.csv"),
        "Table_S4_peak_shape_metrics":shape_metrics(),
        "Table_S5B_rule_S_calibration":read(SHORTLIST/"S_training_calibration.csv").assign(Analysis="Post hoc"),
        "Table_S10_application_Tf":read(SHORTLIST/"application_Tf_records.csv").assign(Analysis="Post hoc"),
        "Table_S11_single_rank_three_layers":read(VALUES/"application_single_three_layers.csv"),
        "Table_S12_pair_rank_three_layers":read(VALUES/"application_pairs_three_layers.csv"),
        "Table_S13_retention_weight_scan":read(VALUES/"retention_weight_scan.csv"),
        "Table_S7_pseudo_samples":pseudo_table(),
        "Table_S8_hierarchical_shortlists":read(SHORTLIST/"hierarchy_pseudo_summary.csv").assign(Analysis="Post hoc"),
        "Table_S6_alternative_peak_quality_rules":alternative_peak_quality_table(),
        "Table_S14_focal_pair_RT":pair_RT(),
    }
    SI.mkdir(parents=True, exist_ok=True)
    payload=[]
    for filename, table in tables.items():
        assert table.columns.is_unique and not table.empty
        write(table,SI,filename)
        payload.append({"name":filename.split("_",1)[0], "file":filename+".csv",
                        "headers":list(table.columns), "rows":table.astype(object).where(pd.notna(table),None).values.tolist()})
    common.atomic_json(OUT/"SI_workbook_input.json",payload)
    print("13 SI CSVs generated.",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recalculate-tables", action="store_true",
                        help="Recalculate supported tables from their upstream results.")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis_output/SI_tables.xlsx")
    options = parser.parse_args()
    if options.recalculate_tables:
        main()
    build_workbook(options.output)
