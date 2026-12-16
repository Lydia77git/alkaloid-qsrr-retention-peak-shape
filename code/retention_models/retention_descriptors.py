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
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
import numpy as np

# ==========================================
# 1. 准备数据
# ==========================================
# 读取包含样本编号的CSV文件（尝试不同编码）
try:
    # 先尝试UTF-8编码
    df_input = pd.read_csv('data/application_compounds.csv', encoding='utf-8')
    print("使用UTF-8编码成功读取文件")
except UnicodeDecodeError:
    try:
        # 如果UTF-8失败，尝试GBK编码（常见的中文编码）
        df_input = pd.read_csv('data/application_compounds.csv', encoding='gbk')
        print("使用GBK编码成功读取文件")
    except UnicodeDecodeError:
        try:
            # 如果GBK也失败，尝试GB2312编码
            df_input = pd.read_csv('data/application_compounds.csv', encoding='gb2312')
            print("使用GB2312编码成功读取文件")
        except UnicodeDecodeError:
            # 如果所有编码都失败，尝试latin-1（最宽松的编码）
            df_input = pd.read_csv('data/application_compounds.csv', encoding='latin-1')
            print("使用latin-1编码成功读取文件")

# 获取样本编号列
sample_ids = df_input['NO.QSRR'].tolist()
# 获取SMILES列
smiles_list = df_input['SMILES'].tolist()
print(f"输入样本数量: {len(smiles_list)}")
print(f"样本编号示例: {sample_ids[:5]}")
print(f"SMILES示例: {smiles_list[:5]}")

# ==========================================
# 2. 初始化描述符计算器
# ==========================================

# 获取RDKit中所有已注册的描述符名称列表
# Descriptors._descList 是一个包含(name, function)元组的列表
descriptor_names = [x[0] for x in Descriptors._descList]

print(f"RDKit可用描述符数量: {len(descriptor_names)}")

# 实例化计算器，传入所有描述符名称
calculator = MoleculeDescriptors.MolecularDescriptorCalculator(descriptor_names)

# ==========================================
# 3. 计算描述符
# ==========================================

descriptor_data = []
valid_smiles_count = 0

print("开始计算描述符...")

for i, smiles in enumerate(smiles_list):
    # 将SMILES转换为Mol对象
    mol = Chem.MolFromSmiles(smiles)
    
    # 错误处理：如果SMILES无效，mol将为None
    if mol is None:
        print(f"警告: 样本索引 {i} (SMILES: {smiles}) 无法解析，已跳过或填充空值。")
        # 填充NaN以保持数据对齐，或者直接continue跳过
        # 这里选择填充NaN，方便后续在Pandas中处理
        descriptor_data.append([np.nan] * len(descriptor_names))
        continue

    # 计算该分子的所有描述符
    # CalcDescriptors 返回一个包含所有值的元组
    descriptors = calculator.CalcDescriptors(mol)
    descriptor_data.append(descriptors)
    valid_smiles_count += 1

# ==========================================
# 4. 结果整理与导出
# ==========================================

# 创建DataFrame
df_descriptors = pd.DataFrame(descriptor_data, columns=descriptor_names)

# 将样本编号加回第一列
df_descriptors.insert(0, 'NO.QSRR', sample_ids)

# 将原始SMILES加回第二列，方便核对
df_descriptors.insert(1, 'SMILES', smiles_list)

# 预览前几行
print("\n计算完成。结果预览：")
print(df_descriptors.head())

# 保存为CSV文件，用于后续QSRR模型训练
output_file = 'rdkit_descriptors_output.csv'
df_descriptors.to_csv(output_file, index=False)
print(f"\n文件已保存至: {output_file}")
print(f"成功处理有效样本: {valid_smiles_count}/{len(smiles_list)}")
print(f"包含的样本编号: {len(sample_ids)}个")
