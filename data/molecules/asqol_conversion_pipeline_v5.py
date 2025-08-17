#!/usr/bin/env python3
"""
ASQOL数据集转换脚本 v5 - 参考ZINC成熟逻辑，标准化处理
使用现有的数据集加载器读取ASQOL数据，然后转换为与ZINC相同的格式

转换规则：
- 原子特征：ASQOL索引 → 原子符号 → 原子序数
- 键类型：单键=1, 双键=2, 三键=3, 芳香键=4, 其他=0
- 保存为整体pkl文件 + 划分index文件
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import MolToImage
import dgl
import torch
from collections import defaultdict, Counter
import logging
from typing import Dict, List, Tuple, Optional, Any
import warnings
import sys
from sklearn.model_selection import train_test_split

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入现有的数据集加载器
from data.data import LoadData

warnings.filterwarnings('ignore')

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 原子序数映射
ATOMIC_NUMBERS = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
    'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18,
    'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26,
    'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34,
    'Br': 35, 'Kr': 36, 'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42,
    'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
    'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57, 'Ce': 58,
    'Pr': 59, 'Nd': 60, 'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64, 'Tb': 65, 'Dy': 66,
    'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70, 'Lu': 71, 'Hf': 72, 'Ta': 73, 'W': 74,
    'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81, 'Pb': 82,
    'Bi': 83, 'Po': 84, 'At': 85, 'Rn': 86
}

# ASQOL数据集的原子类型映射（根据atom and bond type mapping.md文件）
# 格式：ASQOL索引 -> 原子符号
ASQOL_INDEX_TO_ATOM = {
    0: 'Br', 1: 'C', 2: 'N', 3: 'O', 4: 'Cl', 5: 'Zn', 6: 'F', 7: 'P', 8: 'S', 9: 'Na',
    10: 'Al', 11: 'Si', 12: 'Mo', 13: 'Ca', 14: 'W', 15: 'Pb', 16: 'B', 17: 'V', 18: 'Co', 19: 'Mg',
    20: 'Bi', 21: 'Fe', 22: 'Ba', 23: 'K', 24: 'Ti', 25: 'Sn', 26: 'Cd', 27: 'I', 28: 'Re', 29: 'Sr',
    30: 'H', 31: 'Cu', 32: 'Ni', 33: 'Lu', 34: 'Pr', 35: 'Te', 36: 'Ce', 37: 'Nd', 38: 'Gd', 39: 'Zr',
    40: 'Mn', 41: 'As', 42: 'Hg', 43: 'Sb', 44: 'Cr', 45: 'Se', 46: 'La', 47: 'Dy', 48: 'Y', 49: 'Pd',
    50: 'Ag', 51: 'In', 52: 'Li', 53: 'Rh', 54: 'Nb', 55: 'Hf', 56: 'Cs', 57: 'Ru', 58: 'Au', 59: 'Sm',
    60: 'Ta', 61: 'Pt', 62: 'Ir', 63: 'Be', 64: 'Ge'
}

# ASQOL数据集的键类型映射（根据atom and bond type mapping.md文件）
# 格式：ASQOL索引 -> 标准化键类型
ASQOL_BOND_MAPPING = {
    0: 0,  # NONE -> 0
    1: 1,  # SINGLE -> 1
    2: 2,  # DOUBLE -> 2
    3: 4,  # AROMATIC -> 4
    4: 3   # TRIPLE -> 3
}

def convert_atom_features(atom_type_idx: int) -> int:
    """将ASQOL原子类型索引转换为原子序数"""
    # 从ASQOL索引获取原子符号
    atom_symbol = ASQOL_INDEX_TO_ATOM.get(atom_type_idx)
    
    if atom_symbol and atom_symbol in ATOMIC_NUMBERS:
        return ATOMIC_NUMBERS[atom_symbol]
    else:
        logger.warning(f"未知原子类型索引: {atom_type_idx}")
        return 0  # 未知原子类型返回0

def convert_bond_features(bond_type_idx: int) -> int:
    """将ASQOL键类型索引转换为标准化编码"""
    return ASQOL_BOND_MAPPING.get(bond_type_idx, 0)

def dgl_graph_to_mol(g: dgl.DGLGraph, mol_idx: int = -1, debug_dir: str = None) -> Optional[Chem.Mol]:
    """将DGL图转换为RDKit分子"""
    try:
        # 创建分子
        mol = Chem.RWMol()
        
        # 获取节点和边信息
        node_features = g.ndata['feat'].numpy()
        edge_features = g.edata['feat'].numpy()
        src, dst = g.edges()
        src, dst = src.numpy(), dst.numpy()
        
        # 添加原子 - 关键修复：正确应用ASQOL原子映射
        atom_indices = {}
        atom_info = []  # 用于调试
        for i, atom_feat in enumerate(node_features):
            # 将ASQOL索引转换为原子序数
            atomic_num = convert_atom_features(int(atom_feat))
            if atomic_num > 0:  # 跳过未知原子类型
                atom = Chem.Atom(atomic_num)
                atom_idx = mol.AddAtom(atom)
                atom_indices[i] = atom_idx
                atom_info.append(f"节点{i}: ASQOL索引{int(atom_feat)} -> 原子序数{atomic_num}")
        
        # 添加键 - 简化逻辑：只添加ID较小的点指向ID较大点的边
        bond_info = []  # 用于调试
        for i, (s, d) in enumerate(zip(src, dst)):
            # 只处理ID较小的点指向ID较大点的边，避免重复
            if s < d and s in atom_indices and d in atom_indices:
                # 应用ASQOL键类型映射
                asqol_bond_type = int(edge_features[i])
                bond_type = convert_bond_features(asqol_bond_type)
                if bond_type > 0:  # 跳过NONE键
                    # 转换键类型
                    rdkit_bond_type = {
                        1: Chem.BondType.SINGLE,
                        2: Chem.BondType.DOUBLE,
                        3: Chem.BondType.TRIPLE,
                        4: Chem.BondType.AROMATIC
                    }.get(bond_type, Chem.BondType.SINGLE)
                    
                    mol.AddBond(atom_indices[s], atom_indices[d], rdkit_bond_type)
                    bond_info.append(f"边{i}: 节点{s}-{d}, ASQOL键类型{asqol_bond_type} -> 标准键类型{bond_type}")
        
        # 转换为分子
        mol = mol.GetMol()
        
        # 清理分子
        mol.UpdatePropertyCache(strict=False)  # 允许超价原子
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SANITIZE_ALL^Chem.SANITIZE_PROPERTIES^Chem.SANITIZE_KEKULIZE)
        return mol
        # return Chem.MolFromSmiles(Chem.MolToSmiles(mol))
        
    except Exception as e:
        logger.warning(f"转换DGL图到RDKit分子失败 (分子{mol_idx}): {e}")
        
        # 调试信息：保存失败的分子图像
        if debug_dir and mol_idx >= 0:
            try:
                # 创建调试目录
                os.makedirs(debug_dir, exist_ok=True)
                
                # 保存分子图像（即使转换失败）
                img_path = os.path.join(debug_dir, f"failed_mol_{mol_idx}.png")
                img = MolToImage(mol, size=(400, 400))
                img.save(img_path)
                
                # 保存调试信息
                debug_info_path = os.path.join(debug_dir, f"failed_mol_{mol_idx}_info.txt")
                with open(debug_info_path, 'w') as f:
                    f.write(f"分子 {mol_idx} 转换失败\n")
                    f.write(f"错误信息: {e}\n\n")
                    f.write("原子信息:\n")
                    for info in atom_info:
                        f.write(f"  {info}\n")
                    f.write("\n键信息:\n")
                    for info in bond_info:
                        f.write(f"  {info}\n")
                    f.write(f"\n节点特征: {node_features.tolist()}\n")
                    f.write(f"边特征: {edge_features.tolist()}\n")
                    f.write(f"边连接: {list(zip(src, dst))}\n")
                
                logger.info(f"调试信息已保存到: {debug_dir}")
                
            except Exception as debug_e:
                logger.error(f"保存调试信息失败: {debug_e}")
        
        return None

def mol_to_simplified_graph(mol: Chem.Mol) -> dgl.DGLGraph:
    """将RDKit分子转换为简化图（不包含氢原子）"""
    try:
        # 获取原子和键信息
        atoms = mol.GetAtoms()
        bonds = mol.GetBonds()
        
        # 创建图
        src, dst = [], []
        edge_features = []
        
        for bond in bonds:
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            
            # 跳过氢原子
            if atoms[begin_idx].GetAtomicNum() == 1 or atoms[end_idx].GetAtomicNum() == 1:
                continue
            
            # 添加边（双向）
            src.extend([begin_idx, end_idx])
            dst.extend([end_idx, begin_idx])
            
            # 获取键类型
            bond_type = bond.GetBondType()
            bond_feature = {
                Chem.BondType.SINGLE: 1,
                Chem.BondType.DOUBLE: 2,
                Chem.BondType.TRIPLE: 3,
                Chem.BondType.AROMATIC: 4
            }.get(bond_type, 1)
            
            edge_features.extend([bond_feature, bond_feature])
        
        # 过滤掉氢原子
        non_h_atoms = [i for i, atom in enumerate(atoms) if atom.GetAtomicNum() != 1]
        atom_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(non_h_atoms)}
        
        # 重新映射边索引
        new_src = [atom_mapping[s] for s in src if s in atom_mapping and dst[src.index(s)] in atom_mapping]
        new_dst = [atom_mapping[d] for d in dst if d in atom_mapping and src[dst.index(d)] in atom_mapping]
        new_edge_features = [ef for i, ef in enumerate(edge_features) 
                           if src[i] in atom_mapping and dst[i] in atom_mapping]
        
        # 创建DGL图
        g = dgl.graph((new_src, new_dst), num_nodes=len(non_h_atoms))
        
        # 添加节点特征（原子序数）
        node_features = [atoms[i].GetAtomicNum() for i in non_h_atoms]
        g.ndata['feat'] = torch.tensor(node_features, dtype=torch.long)
        
        # 添加边特征
        g.edata['feat'] = torch.tensor(new_edge_features, dtype=torch.long)
        
        return g
        
    except Exception as e:
        logger.error(f"转换分子到简化图失败: {e}")
        return None

def mol_to_explicit_h_graph(mol: Chem.Mol) -> dgl.DGLGraph:
    """将RDKit分子转换为显式氢原子图"""
    try:
        # 添加显式氢原子
        mol_with_h = Chem.AddHs(mol)
        
        # 获取原子和键信息
        atoms = mol_with_h.GetAtoms()
        bonds = mol_with_h.GetBonds()
        
        # 创建图
        src, dst = [], []
        edge_features = []
        
        for bond in bonds:
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            
            # 添加边（双向）
            src.extend([begin_idx, end_idx])
            dst.extend([end_idx, begin_idx])
            
            # 获取键类型
            bond_type = bond.GetBondType()
            bond_feature = {
                Chem.BondType.SINGLE: 1,
                Chem.BondType.DOUBLE: 2,
                Chem.BondType.TRIPLE: 3,
                Chem.BondType.AROMATIC: 4
            }.get(bond_type, 1)
            
            edge_features.extend([bond_feature, bond_feature])
        
        # 创建DGL图
        g = dgl.graph((src, dst), num_nodes=len(atoms))
        
        # 添加节点特征（原子序数）
        node_features = [atom.GetAtomicNum() for atom in atoms]
        g.ndata['feat'] = torch.tensor(node_features, dtype=torch.long)
        
        # 添加边特征
        g.edata['feat'] = torch.tensor(edge_features, dtype=torch.long)
        
        return g
        
    except Exception as e:
        logger.error(f"转换分子到显式氢原子图失败: {e}")
        return None

def generate_four_smiles_formats(mol: Chem.Mol) -> Dict[str, str]:
    """生成四种不同格式的SMILES"""
    try:
        # SMILES 1: 直接SMILES
        smiles_1 = Chem.MolToSmiles(mol)
        
        # SMILES 2: 显式氢原子SMILES
        smiles_2 = Chem.MolToSmiles(mol, allHsExplicit=True)
        
        # SMILES 3: 添加氢原子SMILES
        mol_with_h = Chem.AddHs(mol)
        smiles_3 = Chem.MolToSmiles(mol_with_h)
        
        # SMILES 4: 添加氢原子+显式氢原子SMILES
        smiles_4 = Chem.MolToSmiles(mol_with_h, allHsExplicit=True)
        
        return {
            'smiles_1': smiles_1,
            'smiles_2': smiles_2,
            'smiles_3': smiles_3,
            'smiles_4': smiles_4
        }
        
    except Exception as e:
        logger.warning(f"生成SMILES失败: {e}")
        return {
            'smiles_1': '',
            'smiles_2': '',
            'smiles_3': '',
            'smiles_4': ''
        }

def process_asqol_dataset():
    """处理ASQOL数据集"""
    logger.info("开始ASQOL数据集转换...")
    
    # 设置路径
    output_dir = "asqol_converted_data_v5"
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 使用LoadData加载数据集
    logger.info("使用LoadData加载ASQOL数据集...")
    dataset = LoadData('AQSOL')
    trainset, valset, testset = dataset.train, dataset.val, dataset.test
    
    logger.info(f"原始数据集划分:")
    logger.info(f"  训练集: {len(trainset)} 个分子")
    logger.info(f"  验证集: {len(valset)} 个分子")
    logger.info(f"  测试集: {len(testset)} 个分子")
    
    # 合并所有数据并处理
    all_data = []
    all_labels = []
    
    # 处理所有数据
    logger.info("处理所有数据...")
    for split_name, split_data in [('train', trainset), ('val', valset), ('test', testset)]:
        logger.info(f"处理{split_name}集...")
        for i in range(len(split_data)):
            if i % 1000 == 0:
                logger.info(f"{split_name}集处理进度: {i}/{len(split_data)}")
            
            dgl_graph, solubility_tensor = split_data[i]
            solubility = solubility_tensor.item()
            
            # 转换DGL图为RDKit分子
            mol = dgl_graph_to_mol(dgl_graph, mol_idx=i)
            if mol is None:
                continue
            
            # 生成简化图
            simplified_g = mol_to_simplified_graph(mol)
            if simplified_g is None:
                continue
            
            # 生成显式氢原子图
            explicit_h_g = mol_to_explicit_h_graph(mol)
            if explicit_h_g is None:
                continue
            
            # 生成四种SMILES格式
            smiles_dict = generate_four_smiles_formats(mol)
            
            # 保存数据
            data_item = {
                'simplified_graph': simplified_g,
                'explicit_h_graph': explicit_h_g,
                'smiles_1': smiles_dict['smiles_1'],
                'smiles_2': smiles_dict['smiles_2'],
                'smiles_3': smiles_dict['smiles_3'],
                'smiles_4': smiles_dict['smiles_4'],
                'label': solubility
            }
            
            all_data.append(data_item)
            all_labels.append(solubility)
    
    logger.info(f"成功处理 {len(all_data)} 个分子")
    
    # 使用标准随机划分生成新的划分索引
    logger.info("使用标准随机划分生成数据集划分...")
    
    # 设置随机种子确保可重现性
    np.random.seed(42)
    
    # 生成索引数组
    indices = np.arange(len(all_data))
    
    # 首先划分出测试集 (20%)
    train_indices, test_indices = train_test_split(
        indices, test_size=0.2, random_state=42, shuffle=True
    )
    
    # 对半分
    test_indices, val_indices = train_test_split(
        test_indices, test_size=0.5,random_state=42, shuffle=True
    )
    
    # 转换为列表并排序
    train_indices = sorted(train_indices.tolist())
    val_indices = sorted(val_indices.tolist())
    test_indices = sorted(test_indices.tolist())
    
    logger.info(f"新的数据集划分:")
    logger.info(f"  训练集: {len(train_indices)} 个分子 ({len(train_indices)/len(all_data)*100:.1f}%)")
    logger.info(f"  验证集: {len(val_indices)} 个分子 ({len(val_indices)/len(all_data)*100:.1f}%)")
    logger.info(f"  测试集: {len(test_indices)} 个分子 ({len(test_indices)/len(all_data)*100:.1f}%)")
    
    # 保存整体数据
    logger.info("保存整体数据...")
    
    # 提取图数据和SMILES数据
    simplified_graphs = [(item['simplified_graph'],item['label']) for item in all_data]
    explicit_h_graphs = [(item['explicit_h_graph'],item['label']) for item in all_data]
    smiles_1_list = [item['smiles_1'] for item in all_data]
    smiles_2_list = [item['smiles_2']for item in all_data]
    smiles_3_list = [item['smiles_3'] for item in all_data]
    smiles_4_list = [item['smiles_4'] for item in all_data]
    
    # 保存图文件
    simplified_path = os.path.join(output_dir, "simplified_graphs.pkl")
    with open(simplified_path, 'wb') as f:
        pickle.dump(simplified_graphs, f)
    
    explicit_h_path = os.path.join(output_dir, "data.pkl")
    with open(explicit_h_path, 'wb') as f:
        pickle.dump(explicit_h_graphs, f)
    
    # 保存SMILES文件
    smiles_files = [
        ("smiles_1_direct.txt", smiles_1_list),
        ("smiles_2_explicit_h.txt", smiles_2_list),
        ("smiles_3_addhs.txt", smiles_3_list),
        ("smiles_4_addhs_explicit_h.txt", smiles_4_list)
    ]
    
    for filename, smiles_list in smiles_files:
        filepath = os.path.join(output_dir, filename)
        with open(filepath, 'w') as f:
            for smiles in smiles_list:
                f.write(smiles + '\n')
        logger.info(f"已保存 {filename}")
    
    # 保存划分索引为三个独立的JSON文件（已排序）
    train_indices_path = os.path.join(output_dir, "train_index.json")
    with open(train_indices_path, 'w') as f:
        json.dump(train_indices, f, indent=2)
    
    val_indices_path = os.path.join(output_dir, "val_index.json")
    with open(val_indices_path, 'w') as f:
        json.dump(val_indices, f, indent=2)
    
    test_indices_path = os.path.join(output_dir, "test_index.json")
    with open(test_indices_path, 'w') as f:
        json.dump(test_indices, f, indent=2)
    
    # 保存统计信息
    stats = {
        "total_molecules": len(all_data),
        "train": {
            "molecules": len(train_indices),
            "indices": train_indices
        },
        "val": {
            "molecules": len(val_indices),
            "indices": val_indices
        },
        "test": {
            "molecules": len(test_indices),
            "indices": test_indices
        },
        "label_stats": {
            "min": float(np.min(all_labels)),
            "max": float(np.max(all_labels)),
            "mean": float(np.mean(all_labels)),
            "std": float(np.std(all_labels))
        }
    }
    
    stats_path = os.path.join(output_dir, "conversion_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"转换完成！共处理了 {len(all_data)} 个分子。")
    logger.info(f"训练集: {len(train_indices)} 个分子")
    logger.info(f"验证集: {len(val_indices)} 个分子")
    logger.info(f"测试集: {len(test_indices)} 个分子")
    logger.info(f"所有文件已保存到目录: {output_dir}")

def test_conversion():
    """测试转换功能"""
    logger.info("=== 测试转换功能 ===")
    
    # 使用LoadData加载少量数据进行测试
    logger.info("使用LoadData加载ASQOL数据集进行测试...")
    dataset = LoadData('AQSOL')
    trainset = dataset.train
    
    # 测试前3个分子
    for i in range(3):
        dgl_graph, solubility_tensor = trainset[i]
        logger.info(f"\n--- 测试分子 {i} ---")
        
        # 转换为RDKit分子
        mol = dgl_graph_to_mol(dgl_graph)
        if mol is None:
            logger.info("转换失败")
            continue
        
        # 生成简化图
        simplified_g = mol_to_simplified_graph(mol)
        logger.info(f"简化图: {simplified_g.num_nodes()} 节点, {simplified_g.num_edges()} 边")
        logger.info(f"节点特征范围: {simplified_g.ndata['feat'].min().item()} - {simplified_g.ndata['feat'].max().item()}")
        
        # 生成显式氢原子图
        explicit_h_g = mol_to_explicit_h_graph(mol)
        logger.info(f"显式氢原子图: {explicit_h_g.num_nodes()} 节点, {explicit_h_g.num_edges()} 边")
        logger.info(f"节点特征范围: {explicit_h_g.ndata['feat'].min().item()} - {explicit_h_g.ndata['feat'].max().item()}")
        
        # 生成四种不同的SMILES并打印
        smiles_dict = generate_four_smiles_formats(mol)
        
        logger.info(f"SMILES 1 (直接): {smiles_dict['smiles_1']}")
        logger.info(f"SMILES 2 (显式H): {smiles_dict['smiles_2']}")
        logger.info(f"SMILES 3 (AddHs): {smiles_dict['smiles_3']}")
        logger.info(f"SMILES 4 (AddHs+显式H): {smiles_dict['smiles_4']}")

if __name__ == "__main__":
    # 先运行测试
    test_conversion()
    
    # 询问是否继续处理完整数据集
    response = input("\n是否继续处理完整的ASQOL数据集？(y/n): ")
    if response.lower() == 'y':
        process_asqol_dataset()
    else:
        logger.info("已取消处理完整数据集。")
