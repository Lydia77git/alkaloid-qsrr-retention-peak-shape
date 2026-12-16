# Manuscript use: Table 1; Table S3; Figure 2; Table S4 for peak-shape validation.
# Inputs: bundled data, model metadata or saved panel CSVs. Outputs: analysis tables, predictions or figures for the listed items.
# Random seed: fixed inputs; see analysis settings when sampling is used. Typical runtime: seconds to minutes depending on the task.

from pathlib import Path as _Path
import sys as _sys

_code = next(path for path in _Path(__file__).resolve().parents if path.name == "code")
for _part in ('common', 'interpretation', 'loading_test', 'peak_shape_classifiers', 'real_sample', 'retention_models', 'scoring_and_ranking', 'simulated_mixtures', 'validation'):
    _module_path = str(_code / _part)
    if _module_path not in _sys.path:
        _sys.path.append(_module_path)

# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, MACCSkeys, rdMolDescriptors
from rdkit.ML.Descriptors import MoleculeDescriptors

# ==========================================
# 1. 准备数据
# ==========================================
# 读取包含样本编号的CSV文件
input_file = 'data/training_compounds.csv'
df_input = pd.read_csv(input_file)

# 获取样本编号列和SMILES列
sample_ids = df_input['NO.QSRR'].tolist()
smiles_list = df_input['SMILES'].tolist()

print(f"输入样本数量: {len(smiles_list)}")
print(f"样本编号示例: {sample_ids[:5]}")

# ==========================================
# 2. 初始化计算器与定义列名
# ==========================================

# --- A. 2D 描述符准备 ---
# 获取RDKit中所有已注册的2D描述符名称
descriptor_names_2d = [x[0] for x in Descriptors._descList]
# 实例化2D计算器
calculator_2d = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names_2d)

# --- B. 3D 描述符准备 ---
# 手动定义我们要计算的3D描述符名称列表
descriptor_names_3d = [
    'PMI1', 'PMI2', 'PMI3', 'NPR1', 'NPR2', 
    'RadiusOfGyration', 'InertialShapeFactor', 
    'Eccentricity', 'Asphericity', 'SpherocityIndex'
]

# --- C. 分子指纹准备 ---
# 定义指纹相关的列名
# MACCS有167位
descriptor_names_maccs = [f'MACCS_{i}' for i in range(167)]
# Morgan指纹我们设定为1024位
descriptor_names_morgan = [f'Morgan_{i}' for i in range(1024)]

# --- D. 总列名 ---
# 将所有列名合并，用于最后创建DataFrame
all_column_names = descriptor_names_2d + descriptor_names_3d + descriptor_names_maccs + descriptor_names_morgan

print(f"计划计算特征总数: {len(all_column_names)} (2D: {len(descriptor_names_2d)}, 3D: {len(descriptor_names_3d)}, FP: {len(descriptor_names_maccs)+len(descriptor_names_morgan)})")

# ==========================================
# 3. 定义辅助计算函数
# ==========================================

def get_3d_features(mol):
    """生成3D构象并计算3D描述符，如果失败返回NaN列表"""
    try:
        # 1. 加氢 (3D计算必须)
        mol_3d = Chem.AddHs(mol)
        # 2. 生成3D构象 (使用ETKDG算法，固定随机种子保证结果可复现)
        res = AllChem.EmbedMolecule(mol_3d, randomSeed=42)
        
        # 如果嵌入失败(res为-1)，返回空值
        if res == -1:
            return [np.nan] * len(descriptor_names_3d)
        
        # 3. 计算特征
        features = [
            rdMolDescriptors.CalcPMI1(mol_3d),
            rdMolDescriptors.CalcPMI2(mol_3d),
            rdMolDescriptors.CalcPMI3(mol_3d),
            rdMolDescriptors.CalcNPR1(mol_3d),
            rdMolDescriptors.CalcNPR2(mol_3d),
            rdMolDescriptors.CalcRadiusOfGyration(mol_3d),
            rdMolDescriptors.CalcInertialShapeFactor(mol_3d),
            rdMolDescriptors.CalcEccentricity(mol_3d),
            rdMolDescriptors.CalcAsphericity(mol_3d),
            rdMolDescriptors.CalcSpherocityIndex(mol_3d)
        ]
        return features
    except Exception as e:
        print(f"3D计算报错: {e}")
        return [np.nan] * len(descriptor_names_3d)

def get_fingerprint_features(mol):
    """计算MACCS和Morgan指纹，返回平铺的列表"""
    # 1. MACCS (167 bits)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_list = [int(x) for x in maccs] # 转为0/1整数列表
    
    # 2. Morgan (Radius=2, 1024 bits)
    morgan = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
    morgan_list = [int(x) for x in morgan]
    
    return maccs_list + morgan_list

# ==========================================
# 4. 主循环计算
# ==========================================

all_data_rows = []
valid_smiles_count = 0

print("开始批量计算...")

for i, smiles in enumerate(smiles_list):
    # 简单的进度显示
    if (i + 1) % 10 == 0:
        print(f"正在处理: {i + 1}/{len(smiles_list)}")

    # 1. 解析SMILES
    mol = Chem.MolFromSmiles(smiles)
    
    # 错误处理
    if mol is None:
        print(f"警告: 样本 {sample_ids[i]} (SMILES: {smiles}) 无效，填充NaN。")
        # 创建一个全为NaN的行
        empty_row = [np.nan] * len(all_column_names)
        all_data_rows.append(empty_row)
        continue

    # 2. 计算2D描述符 (返回的是tuple，转为list)
    features_2d = list(calculator_2d.CalcDescriptors(mol))
    
    # 3. 计算3D描述符
    features_3d = get_3d_features(mol)
    
    # 4. 计算指纹
    features_fp = get_fingerprint_features(mol)
    
    # 5. 合并该样本的所有特征
    # 列表相加会拼接在一起
    full_row = features_2d + features_3d + features_fp
    
    all_data_rows.append(full_row)
    valid_smiles_count += 1

# ==========================================
# 5. 结果整理与导出
# ==========================================

# 创建DataFrame
df_descriptors = pd.DataFrame(all_data_rows, columns=all_column_names)

# 将样本编号和SMILES加回前两列
df_descriptors.insert(0, 'SMILES', smiles_list)
df_descriptors.insert(0, 'NO.QSRR', sample_ids)

# 预览
print("\n计算完成。结果预览：")
print(df_descriptors.iloc[:, :10].head()) # 只看前10列防止刷屏

# 保存
output_file = 'rdkit_full_descriptors_output.csv'
df_descriptors.to_csv(output_file, index=False)

print(f"\n文件已保存至: {output_file}")
print(f"成功处理有效样本: {valid_smiles_count}/{len(smiles_list)}")
print(f"最终数据维度: {df_descriptors.shape}")
