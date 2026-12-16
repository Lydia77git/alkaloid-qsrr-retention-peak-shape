# Manuscript use: Figure 3; Tables S4, S5 and S10.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_peak_shape_descriptors.py

Purpose
-------
Calculate extra tailing-factor-relevant molecular descriptors from SMILES.
This script is designed for datasets that already contain the standard RDKit
2D descriptor table. It therefore focuses on additional descriptors that are
more directly related to peak tailing mechanisms, including ionizable/basic
substructure proxies, acidic group proxies, heteroatom ratios, Gasteiger charge
statistics, and optional Morgan fingerprint bits.

Typical use
-----------
python build_peak_shape_descriptors.py \
  --input tf_data_with_smiles.csv \
  --output tf_data_with_tail_enhanced_descriptors.csv \
  --smiles-col SMILES \
  --morgan-bits 256

Notes
-----
- RDKit does not provide reliable built-in pKa/logD prediction. The descriptors
  here are proxy descriptors for ionization/secondary interactions.
- Existing columns are not overwritten. If a generated descriptor name already
  exists in the input table, the script appends a suffix "_enh".
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)


import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Crippen, rdMolDescriptors
    from rdkit.Chem import rdPartialCharges
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "RDKit is required. Please install/use the conda environment that has rdkit installed."
    ) from exc

RDLogger.DisableLog("rdApp.*")


# -----------------------------------------------------------------------------
# SMARTS patterns
# -----------------------------------------------------------------------------

SMARTS_PATTERNS: Dict[str, str] = {
    # Basic / nitrogen-containing proxies
    "tail_basic_n_total_proxy": "[NX3;!$(NC=O);!$(N[S](=O)=O);!$(n)]",
    "tail_primary_amine": "[NX3;H2;!$(NC=O);!$(N[S](=O)=O)]",
    "tail_secondary_amine": "[NX3;H1;!$(NC=O);!$(N[S](=O)=O)]",
    "tail_tertiary_amine": "[NX3;H0;!$(NC=O);!$(N[S](=O)=O);!$(n)]",
    "tail_aromatic_n": "[n]",
    "tail_pyridine_like_n": "[n;H0]",
    "tail_pyrrole_like_nh": "[nH]",
    "tail_quaternary_ammonium": "[N+]",
    "tail_amide_n": "[NX3][CX3](=[OX1])",
    "tail_sulfonamide_n": "[NX3][SX4](=O)(=O)",
    "tail_guanidine_like": "[NX3][CX3](=[NX2])[NX3]",
    "tail_amidine_like": "[NX3][CX3]=[NX2]",
    "tail_aniline_like_n": "[NX3;!$(NC=O)]c",
    "tail_morpholine_like": "[NX3;r6][CX4;r6][CX4;r6][OX2;r6]",
    "tail_piperidine_like": "[NX3;r6]1CCCCC1",
    "tail_piperazine_like": "[NX3;r6]1CCNCC1",
    # Acidic proxies
    "tail_carboxylic_acid": "[CX3](=O)[OX2H1]",
    "tail_carboxylate": "[CX3](=O)[O-]",
    "tail_sulfonic_acid": "[SX4](=O)(=O)[OX2H1]",
    "tail_sulfonate": "[SX4](=O)(=O)[O-]",
    "tail_phosphoric_acid": "[PX4](=O)([OX2H1])([OX2H1])",
    "tail_phosphate_anion": "[PX4](=O)([O-])([O-])",
    "tail_tetrazole": "c1nn[nH]n1",
    "tail_phenol": "c[OX2H]",
    "tail_enol_or_alcohol_oh": "[#6][OX2H]",
    # Ionic and polar interaction proxies
    "tail_formal_cation_atoms": "[*+]",
    "tail_formal_anion_atoms": "[*-]",
    "tail_hetero_aromatic_ring_atom": "[a;!#6]",
    "tail_halogen_atoms": "[F,Cl,Br,I]",
    "tail_thioether_or_thiol_s": "[SX2]",
    "tail_sulfone_or_sulfoxide_s": "[SX4](=O)",
    "tail_ether_o": "[OD2]([#6])[#6]",
    "tail_carbonyl_o": "[CX3]=[OX1]",
}

# Precompile valid SMARTS once.
COMPILED_SMARTS: Dict[str, Chem.Mol] = {}
for _name, _smarts in SMARTS_PATTERNS.items():
    _mol = Chem.MolFromSmarts(_smarts)
    if _mol is not None:
        COMPILED_SMARTS[_name] = _mol


def _safe_divide(num: float, den: float) -> float:
    if den is None or den == 0 or (isinstance(den, float) and np.isnan(den)):
        return 0.0
    return float(num) / float(den)


def _count_atoms_by_atomic_num(mol: Chem.Mol, atomic_num: int) -> int:
    return int(sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == atomic_num))


def _count_unique_smarts_matches(mol: Chem.Mol, patt: Chem.Mol) -> int:
    """Count unique SMARTS matches. For single-atom SMARTS this is atom count."""
    try:
        matches = mol.GetSubstructMatches(patt, uniquify=True)
        return int(len(matches))
    except Exception:
        return 0


def _gasteiger_charge_stats(mol: Chem.Mol) -> Dict[str, float]:
    """Compute robust Gasteiger charge statistics."""
    out = {
        "tail_charge_sum": np.nan,
        "tail_charge_mean": np.nan,
        "tail_charge_std": np.nan,
        "tail_charge_min": np.nan,
        "tail_charge_max": np.nan,
        "tail_abs_charge_sum": np.nan,
        "tail_abs_charge_mean": np.nan,
        "tail_pos_charge_sum": np.nan,
        "tail_neg_charge_sum_abs": np.nan,
        "tail_pos_charge_atom_count": np.nan,
        "tail_neg_charge_atom_count": np.nan,
        "tail_n_charge_mean": np.nan,
        "tail_n_charge_min": np.nan,
        "tail_n_charge_max": np.nan,
        "tail_o_charge_mean": np.nan,
        "tail_o_charge_min": np.nan,
        "tail_o_charge_max": np.nan,
        "tail_charge_separation": np.nan,
    }
    try:
        mol2 = Chem.Mol(mol)
        rdPartialCharges.ComputeGasteigerCharges(mol2, nIter=12, throwOnParamFailure=False)
        charges = []
        n_charges = []
        o_charges = []
        for atom in mol2.GetAtoms():
            raw = atom.GetProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else "nan"
            try:
                val = float(raw)
            except Exception:
                val = np.nan
            if not np.isfinite(val):
                continue
            charges.append(val)
            if atom.GetAtomicNum() == 7:
                n_charges.append(val)
            elif atom.GetAtomicNum() == 8:
                o_charges.append(val)

        if len(charges) == 0:
            return out
        arr = np.asarray(charges, dtype=float)
        pos = arr[arr > 0]
        neg = arr[arr < 0]
        out.update({
            "tail_charge_sum": float(arr.sum()),
            "tail_charge_mean": float(arr.mean()),
            "tail_charge_std": float(arr.std(ddof=0)),
            "tail_charge_min": float(arr.min()),
            "tail_charge_max": float(arr.max()),
            "tail_abs_charge_sum": float(np.abs(arr).sum()),
            "tail_abs_charge_mean": float(np.abs(arr).mean()),
            "tail_pos_charge_sum": float(pos.sum()) if len(pos) else 0.0,
            "tail_neg_charge_sum_abs": float(np.abs(neg).sum()) if len(neg) else 0.0,
            "tail_pos_charge_atom_count": float(len(pos)),
            "tail_neg_charge_atom_count": float(len(neg)),
            "tail_charge_separation": float((pos.sum() if len(pos) else 0.0) + (np.abs(neg).sum() if len(neg) else 0.0)),
        })
        if n_charges:
            n_arr = np.asarray(n_charges, dtype=float)
            out.update({
                "tail_n_charge_mean": float(n_arr.mean()),
                "tail_n_charge_min": float(n_arr.min()),
                "tail_n_charge_max": float(n_arr.max()),
            })
        if o_charges:
            o_arr = np.asarray(o_charges, dtype=float)
            out.update({
                "tail_o_charge_mean": float(o_arr.mean()),
                "tail_o_charge_min": float(o_arr.min()),
                "tail_o_charge_max": float(o_arr.max()),
            })
    except Exception:
        pass
    return out


def calculate_tail_descriptors_for_mol(
    mol: Optional[Chem.Mol],
    add_morgan: bool = True,
    morgan_bits: int = 256,
    morgan_radius: int = 2,
    morgan_prefix: str = "tail_morgan_r2",
) -> Dict[str, float]:
    """Calculate enhanced tailing-related descriptors for one molecule."""
    if mol is None:
        desc: Dict[str, float] = {name: np.nan for name in COMPILED_SMARTS}
        base_names = [
            "tail_valid_mol", "tail_formal_charge", "tail_heavy_atom_count", "tail_n_count", "tail_o_count",
            "tail_s_count", "tail_p_count", "tail_halogen_count", "tail_hetero_atom_count",
            "tail_n_ratio", "tail_o_ratio", "tail_s_ratio", "tail_p_ratio", "tail_hetero_ratio",
            "tail_no_ratio", "tail_basic_to_acidic_proxy_ratio", "tail_ionic_atom_count",
            "tail_ionic_balance", "tail_tpsa_per_heavy_atom", "tail_logp_per_heavy_atom",
            "tail_hba_hbd_ratio_proxy", "tail_charge_density_abs", "tail_charge_density_pos",
            "tail_charge_density_neg_abs",
        ]
        for name in base_names:
            desc[name] = np.nan
        desc.update({
            "tail_charge_sum": np.nan,
            "tail_charge_mean": np.nan,
            "tail_charge_std": np.nan,
            "tail_charge_min": np.nan,
            "tail_charge_max": np.nan,
            "tail_abs_charge_sum": np.nan,
            "tail_abs_charge_mean": np.nan,
            "tail_pos_charge_sum": np.nan,
            "tail_neg_charge_sum_abs": np.nan,
            "tail_pos_charge_atom_count": np.nan,
            "tail_neg_charge_atom_count": np.nan,
            "tail_n_charge_mean": np.nan,
            "tail_n_charge_min": np.nan,
            "tail_n_charge_max": np.nan,
            "tail_o_charge_mean": np.nan,
            "tail_o_charge_min": np.nan,
            "tail_o_charge_max": np.nan,
            "tail_charge_separation": np.nan,
        })
        if add_morgan:
            for i in range(morgan_bits):
                desc[f"{morgan_prefix}_{i:04d}"] = 0
        return desc

    desc = {"tail_valid_mol": 1.0}

    # SMARTS counts
    for name, patt in COMPILED_SMARTS.items():
        desc[name] = float(_count_unique_smarts_matches(mol, patt))

    heavy = max(1, mol.GetNumHeavyAtoms())
    n_count = _count_atoms_by_atomic_num(mol, 7)
    o_count = _count_atoms_by_atomic_num(mol, 8)
    s_count = _count_atoms_by_atomic_num(mol, 16)
    p_count = _count_atoms_by_atomic_num(mol, 15)
    halogen_count = int(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in {9, 17, 35, 53}))
    hetero_count = int(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in {1, 6}))
    formal_charge = Chem.GetFormalCharge(mol)

    desc.update({
        "tail_formal_charge": float(formal_charge),
        "tail_heavy_atom_count": float(heavy),
        "tail_n_count": float(n_count),
        "tail_o_count": float(o_count),
        "tail_s_count": float(s_count),
        "tail_p_count": float(p_count),
        "tail_halogen_count": float(halogen_count),
        "tail_hetero_atom_count": float(hetero_count),
        "tail_n_ratio": _safe_divide(n_count, heavy),
        "tail_o_ratio": _safe_divide(o_count, heavy),
        "tail_s_ratio": _safe_divide(s_count, heavy),
        "tail_p_ratio": _safe_divide(p_count, heavy),
        "tail_hetero_ratio": _safe_divide(hetero_count, heavy),
        "tail_no_ratio": _safe_divide(n_count + o_count, heavy),
    })

    acidic_proxy = (
        desc.get("tail_carboxylic_acid", 0)
        + desc.get("tail_carboxylate", 0)
        + desc.get("tail_sulfonic_acid", 0)
        + desc.get("tail_sulfonate", 0)
        + desc.get("tail_phosphoric_acid", 0)
        + desc.get("tail_phosphate_anion", 0)
        + desc.get("tail_tetrazole", 0)
        + 0.5 * desc.get("tail_phenol", 0)
    )
    basic_proxy = (
        desc.get("tail_basic_n_total_proxy", 0)
        + desc.get("tail_pyridine_like_n", 0)
        + desc.get("tail_quaternary_ammonium", 0)
        + desc.get("tail_guanidine_like", 0)
        + desc.get("tail_amidine_like", 0)
    )
    ionic_atom_count = desc.get("tail_formal_cation_atoms", 0) + desc.get("tail_formal_anion_atoms", 0)
    ionic_balance = desc.get("tail_formal_cation_atoms", 0) - desc.get("tail_formal_anion_atoms", 0)

    # RDKit-derived quantities used only as ratios/proxies. These may already exist in the input;
    # ratio descriptors are still useful because they normalize by molecular size.
    try:
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    except Exception:
        tpsa = np.nan
    try:
        logp = float(Crippen.MolLogP(mol))
    except Exception:
        logp = np.nan
    try:
        hba = float(rdMolDescriptors.CalcNumHBA(mol))
        hbd = float(rdMolDescriptors.CalcNumHBD(mol))
    except Exception:
        hba, hbd = np.nan, np.nan

    desc.update({
        "tail_acidic_group_proxy": float(acidic_proxy),
        "tail_basic_group_proxy": float(basic_proxy),
        "tail_basic_minus_acidic_proxy": float(basic_proxy - acidic_proxy),
        "tail_basic_to_acidic_proxy_ratio": _safe_divide(basic_proxy + 1.0, acidic_proxy + 1.0),
        "tail_ionic_atom_count": float(ionic_atom_count),
        "tail_ionic_balance": float(ionic_balance),
        "tail_tpsa_per_heavy_atom": _safe_divide(tpsa, heavy) if np.isfinite(tpsa) else np.nan,
        "tail_logp_per_heavy_atom": _safe_divide(logp, heavy) if np.isfinite(logp) else np.nan,
        "tail_hba_hbd_ratio_proxy": _safe_divide((hba if np.isfinite(hba) else 0.0) + 1.0, (hbd if np.isfinite(hbd) else 0.0) + 1.0),
    })

    # Charge statistics and charge densities.
    charge_stats = _gasteiger_charge_stats(mol)
    desc.update(charge_stats)
    desc.update({
        "tail_charge_density_abs": _safe_divide(desc.get("tail_abs_charge_sum", 0.0), heavy),
        "tail_charge_density_pos": _safe_divide(desc.get("tail_pos_charge_sum", 0.0), heavy),
        "tail_charge_density_neg_abs": _safe_divide(desc.get("tail_neg_charge_sum_abs", 0.0), heavy),
    })

    # Optional Morgan fingerprint bits as additional structure-fragment features.
    if add_morgan:
        try:
            bitvect = AllChem.GetMorganFingerprintAsBitVect(mol, radius=morgan_radius, nBits=morgan_bits)
            arr = np.zeros((morgan_bits,), dtype=int)
            # ConvertToNumpyArray lives under DataStructs.
            from rdkit import DataStructs
            DataStructs.ConvertToNumpyArray(bitvect, arr)
            for i, v in enumerate(arr):
                desc[f"{morgan_prefix}_{i:04d}"] = int(v)
        except Exception:
            for i in range(morgan_bits):
                desc[f"{morgan_prefix}_{i:04d}"] = 0

    return desc


def make_unique_new_columns(existing_cols: Iterable[str], new_cols: Iterable[str], suffix: str = "_enh") -> Dict[str, str]:
    """Map generated descriptor names to non-conflicting output names."""
    existing = set(existing_cols)
    mapping = {}
    used = set(existing)
    for col in new_cols:
        out = col
        if out in used:
            k = 1
            out = f"{col}{suffix}"
            while out in used:
                k += 1
                out = f"{col}{suffix}{k}"
        mapping[col] = out
        used.add(out)
    return mapping


def build_descriptors(
    df: pd.DataFrame,
    smiles_col: str,
    add_morgan: bool = True,
    morgan_bits: int = 256,
    morgan_radius: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' was not found. Available columns include: {df.columns[:20].tolist()} ...")

    records: List[Dict[str, float]] = []
    status_rows: List[Dict[str, object]] = []
    for idx, smi in enumerate(df[smiles_col].tolist()):
        mol = None
        status = "ok"
        if pd.isna(smi) or str(smi).strip() == "":
            status = "missing_smiles"
        else:
            try:
                mol = Chem.MolFromSmiles(str(smi).strip())
                if mol is None:
                    status = "invalid_smiles"
            except Exception:
                status = "invalid_smiles"
                mol = None
        desc = calculate_tail_descriptors_for_mol(
            mol,
            add_morgan=add_morgan,
            morgan_bits=morgan_bits,
            morgan_radius=morgan_radius,
            morgan_prefix=f"tail_morgan_r{morgan_radius}",
        )
        records.append(desc)
        status_rows.append({"row_index": idx, "smiles": smi, "descriptor_status": status})

    desc_df_raw = pd.DataFrame(records)
    col_mapping = make_unique_new_columns(df.columns, desc_df_raw.columns)
    desc_df = desc_df_raw.rename(columns=col_mapping)
    descriptor_cols = list(desc_df.columns)
    out_df = pd.concat([df.reset_index(drop=True), desc_df.reset_index(drop=True)], axis=1)
    status_df = pd.DataFrame(status_rows)
    return out_df, status_df, descriptor_cols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate tailing-factor enhanced descriptors from SMILES.")
    parser.add_argument("--input", required=True, help="Input CSV containing SMILES and existing RDKit descriptors.")
    parser.add_argument("--output", required=True, help="Output CSV with additional enhanced descriptors.")
    parser.add_argument("--smiles-col", default="SMILES", help="SMILES column name. Default: SMILES")
    parser.add_argument("--no-morgan", action="store_true", help="Disable Morgan fingerprint bits.")
    parser.add_argument("--morgan-bits", type=int, default=256, help="Number of Morgan fingerprint bits. Default: 256")
    parser.add_argument("--morgan-radius", type=int, default=2, help="Morgan fingerprint radius. Default: 2")
    parser.add_argument("--encoding", default="utf-8-sig", help="CSV encoding for output. Default: utf-8-sig")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    df = pd.read_csv(args.input)
    out_df, status_df, descriptor_cols = build_descriptors(
        df,
        smiles_col=args.smiles_col,
        add_morgan=not args.no_morgan,
        morgan_bits=args.morgan_bits,
        morgan_radius=args.morgan_radius,
    )

    out_df.to_csv(args.output, index=False, encoding=args.encoding)
    status_path = os.path.splitext(args.output)[0] + "_descriptor_status.csv"
    list_path = os.path.splitext(args.output)[0] + "_descriptor_columns.txt"
    meta_path = os.path.splitext(args.output)[0] + "_descriptor_meta.json"

    status_df.to_csv(status_path, index=False, encoding=args.encoding)
    with open(list_path, "w", encoding="utf-8") as f:
        for col in descriptor_cols:
            f.write(col + "\n")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "input": args.input,
                "output": args.output,
                "smiles_col": args.smiles_col,
                "n_input_rows": int(len(df)),
                "n_added_descriptors": int(len(descriptor_cols)),
                "add_morgan": bool(not args.no_morgan),
                "morgan_bits": int(args.morgan_bits),
                "morgan_radius": int(args.morgan_radius),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    n_ok = int((status_df["descriptor_status"] == "ok").sum())
    n_bad = int(len(status_df) - n_ok)
    print(f"Input rows: {len(df)}")
    print(f"Added descriptors: {len(descriptor_cols)}")
    print(f"Valid SMILES: {n_ok}; missing/invalid: {n_bad}")
    print(f"Saved: {args.output}")
    print(f"Status: {status_path}")
    print(f"Descriptor list: {list_path}")


if __name__ == "__main__":
    main()
