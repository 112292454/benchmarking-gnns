import torch
import dgl
import re
import pickle
import os
import sys
import json
from rdkit import Chem
from rdkit.Chem.Draw import MolToImage
from rdkit.Chem import Descriptors
import matplotlib.pyplot as plt
import numpy as np

# 添加项目根目录到Python路径
project_root = '/home/gzy/py/benchmarking-gnns'
sys.path.insert(0, project_root)

from data.data import LoadData

# --- 1. 定义 ZINC 数据集的特征映射关系 ---
ATOM_MAP = {
    'C': 0, 'O': 1, 'N': 2, 'F': 3, 'C H1': 4, 'S': 5, 'Cl': 6, 'O -': 7,
    'N H1 +': 8, 'Br': 9, 'N H3 +': 10, 'N H2 +': 11, 'N +': 12, 'N -': 13,
    'S -': 14, 'I': 15, 'P': 16, 'O H1 +': 17, 'N H1 -': 18, 'O +': 19,
    'S +': 20, 'P H1': 21, 'P H2': 22, 'C H2 -': 23, 'P +': 24,
    'S H1 +': 25, 'C H1 -': 26, 'P H1 +': 27
}
BOND_MAP = {'NONE': 0, 'SINGLE': 1, 'DOUBLE': 2, 'TRIPLE': 3}

# --- 2. 创建反向映射和 RDKit 特定映射 ---
ATOM_MAP_REV = {v: k for k, v in ATOM_MAP.items()}
BOND_MAP_REV = {v: k for k, v in BOND_MAP.items()}
RDKIT_BOND_MAP = {
    'SINGLE': Chem.BondType.SINGLE,
    'DOUBLE': Chem.BondType.DOUBLE,
    'TRIPLE': Chem.BondType.TRIPLE,
}

# --- 3. 原子序数映射 ---
ATOMIC_NUMBERS = {
    'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53
}

# --- 4. 辅助函数 ---
def parse_atom_feature(feature_str):
    """解析原子特征字符串，返回原子符号、氢原子数和电荷"""
    match = re.match(r'([A-Z][a-z]?)', feature_str)
    symbol = match.group(1)
    h_match = re.search(r'H(\d)', feature_str)
    num_explicit_hs = int(h_match.group(1)) if h_match else 0
    charge = 0
    if '+' in feature_str:
        charge = feature_str.count('+')
    elif '-' in feature_str:
        charge = -feature_str.count('-')
    return symbol, num_explicit_hs, charge

def dgl_graph_to_mol(g: dgl.DGLGraph):
    """将 DGL 图对象转换为 RDKit 的 Mol 对象"""
    mol = Chem.RWMol()

    # 添加原子
    node_features = g.ndata['feat']
    for feature_idx in node_features:
        feature_str = ATOM_MAP_REV.get(feature_idx.item())
        if feature_str is None:
            print(f"警告: 未知的原子特征索引 {feature_idx.item()}")
            return None
        symbol, num_hs, charge = parse_atom_feature(feature_str)
        atom = Chem.Atom(symbol)
        atom.SetNumExplicitHs(num_hs)
        atom.SetFormalCharge(charge)
        mol.AddAtom(atom)

    # 添加化学键
    u, v = g.edges()
    edge_features = g.edata['feat']
    processed_bonds = set()
    for i in range(g.num_edges()):
        src_node, dst_node = u[i].item(), v[i].item()
        if tuple(sorted((src_node, dst_node))) in processed_bonds:
            continue
        bond_feature_idx = edge_features[i].item()
        bond_str = BOND_MAP_REV.get(bond_feature_idx)
        if bond_str is None or bond_str == 'NONE':
            continue
        bond_type = RDKIT_BOND_MAP[bond_str]
        mol.AddBond(src_node, dst_node, bond_type)
        processed_bonds.add(tuple(sorted((src_node, dst_node))))

    try:
        final_mol = mol.GetMol()
        Chem.SanitizeMol(final_mol)
        return final_mol
    except Exception as e:
        print(f"RDKit 转换失败: {e}")
        return None

def mol_to_simplified_graph(mol):
    """将RDKit分子转换为简化的图（使用原子序数作为节点特征）"""
    # 添加节点（原子序数特征）
    num_atoms = mol.GetNumAtoms()
    node_features = []
    for atom in mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        node_features.append(atomic_num)
    
    # 准备边数据
    src_nodes = []
    dst_nodes = []
    edge_features = []
    
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        
        # 转换化学键类型
        if bond_type == Chem.BondType.SINGLE:
            bond_feature = 1
        elif bond_type == Chem.BondType.DOUBLE:
            bond_feature = 2
        elif bond_type == Chem.BondType.TRIPLE:
            bond_feature = 3
        elif bond_type == Chem.BondType.AROMATIC:  # 芳香键等
            bond_feature = 4
        else:
            bond_feature = 0
            print(f"警告: 未知的化学键类型 {bond_type}")
        
        # 添加双向边
        src_nodes.extend([begin_idx, end_idx])
        dst_nodes.extend([end_idx, begin_idx])
        edge_features.extend([bond_feature, bond_feature])
    
    # 创建DGL图
    g = dgl.graph((src_nodes, dst_nodes), num_nodes=num_atoms)
    g.ndata['feat'] = torch.tensor(node_features, dtype=torch.long)
    g.edata['feat'] = torch.tensor(edge_features, dtype=torch.long)
    
    return g

def mol_to_explicit_h_graph(mol):
    """将RDKit分子转换为显式氢原子图"""
    # 创建包含显式氢原子的分子
    explicit_mol = Chem.AddHs(mol)
    # 添加节点（原子序数特征）
    num_atoms = explicit_mol.GetNumAtoms()
    node_features = []
    for atom in explicit_mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        node_features.append(atomic_num)
    
    # 准备边数据
    src_nodes = []
    dst_nodes = []
    edge_features = []
    
    for bond in explicit_mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        
        # 转换化学键类型
        if bond_type == Chem.BondType.SINGLE:
            bond_feature = 1
        elif bond_type == Chem.BondType.DOUBLE:
            bond_feature = 2
        elif bond_type == Chem.BondType.TRIPLE:
            bond_feature = 3
        elif bond_type == Chem.BondType.AROMATIC:  # 芳香键等
            bond_feature = 4
        else:
            bond_feature = 0
            print(f"警告: 未知的化学键类型 {bond_type}")
        
        # 添加双向边
        src_nodes.extend([begin_idx, end_idx])
        dst_nodes.extend([end_idx, begin_idx])
        edge_features.extend([bond_feature, bond_feature])
    
    # 创建DGL图
    g = dgl.graph((src_nodes, dst_nodes), num_nodes=num_atoms)
    g.ndata['feat'] = torch.tensor(node_features, dtype=torch.long)
    g.edata['feat'] = torch.tensor(edge_features, dtype=torch.long)
    
    return g

def generate_four_smiles_formats(mol):
    """
    生成分子的四种SMILES表示格式
    
    Args:
        mol: RDKit分子对象
    
    Returns:
        dict: 包含四种SMILES格式的字典
        - smiles_1: 重建后的分子直接转SMILES
        - smiles_2: 指定显示氢原子
        - smiles_3: 添加氢原子后转SMILES
        - smiles_4: 添加氢原子并指定显示
    """
    smiles_1 = Chem.MolToSmiles(mol)  # 重建后的分子直接转SMILES
    smiles_2 = Chem.MolToSmiles(mol, allHsExplicit=True)  # 指定显示氢原子
    smiles_3 = Chem.MolToSmiles(Chem.AddHs(mol))  # 添加氢原子后转SMILES
    smiles_4 = Chem.MolToSmiles(Chem.AddHs(mol), allHsExplicit=True)  # 添加氢原子并指定显示
    
    return {
        'smiles_1': smiles_1,
        'smiles_2': smiles_2,
        'smiles_3': smiles_3,
        'smiles_4': smiles_4
    }

def process_dataset_split(dataset, split_name):
    """处理单个数据集划分"""
    print(f"处理{split_name} ({len(dataset)} 个分子)...")
    
    simplified_graphs = []
    explicit_h_graphs = []
    smiles_1_list = []
    smiles_2_list = []
    smiles_3_list = []
    smiles_4_list = []
    
    for i, (dgl_graph, label) in enumerate(dataset):
        if i % 1000 == 0:
            print(f"  处理进度: {i}/{len(dataset)}")
        
        # 转换为RDKit分子
        mol = dgl_graph_to_mol(dgl_graph)
        if mol is None:
            continue
        
        # 生成简化图
        simplified_g = mol_to_simplified_graph(mol)
        simplified_graphs.append((simplified_g, label))
        
        # 生成显式氢原子图
        explicit_h_g = mol_to_explicit_h_graph(mol)
        explicit_h_graphs.append((explicit_h_g, label))
        
        # 生成四种不同的SMILES字符串
        smiles_dict = generate_four_smiles_formats(mol)
        
        smiles_1_list.append(smiles_dict['smiles_1'])
        smiles_2_list.append(smiles_dict['smiles_2'])
        smiles_3_list.append(smiles_dict['smiles_3'])
        smiles_4_list.append(smiles_dict['smiles_4'])
    
    return {
        'simplified_graphs': simplified_graphs,
        'explicit_h_graphs': explicit_h_graphs,
        'smiles_1': smiles_1_list,
        'smiles_2': smiles_2_list,
        'smiles_3': smiles_3_list,
        'smiles_4': smiles_4_list
    }

def process_zinc_dataset_with_splits():
    """处理ZINC数据集，保持数据集划分"""
    
    # 创建输出目录
    output_dir = "zinc_converted_data_with_splits"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 加载ZINC数据集
    print("正在加载ZINC数据集...")
    dataset = LoadData('ZINC')
    trainset, valset, testset = dataset.train, dataset.val, dataset.test
    
    print(f"数据集划分:")
    print(f"  训练集: {len(trainset)} 个分子")
    print(f"  验证集: {len(valset)} 个分子")
    print(f"  测试集: {len(testset)} 个分子")
    
    # 处理各个数据集划分
    train_data = process_dataset_split(trainset, "训练集")
    val_data = process_dataset_split(valset, "验证集")
    test_data = process_dataset_split(testset, "测试集")
    
    # 保存各个划分的数据
    splits = {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }
    
    for split_name, split_data in splits.items():
        split_dir = os.path.join(output_dir, split_name)
        if not os.path.exists(split_dir):
            os.makedirs(split_dir)
        
        # 保存图数据
        simplified_path = os.path.join(split_dir, "simplified_graphs.pkl")
        with open(simplified_path, 'wb') as f:
            pickle.dump(split_data['simplified_graphs'], f)
        
        explicit_h_path = os.path.join(split_dir, "explicit_h_graphs.pkl")
        with open(explicit_h_path, 'wb') as f:
            pickle.dump(split_data['explicit_h_graphs'], f)
        
        # 保存SMILES文件
        smiles_files = [
            ("smiles_1_direct.txt", split_data['smiles_1']),
            ("smiles_2_explicit_h.txt", split_data['smiles_2']),
            ("smiles_3_addhs.txt", split_data['smiles_3']),
            ("smiles_4_addhs_explicit_h.txt", split_data['smiles_4'])
        ]
        
        for filename, smiles_list in smiles_files:
            filepath = os.path.join(split_dir, filename)
            with open(filepath, 'w') as f:
                for smiles in smiles_list:
                    f.write(smiles + '\n')
        
        print(f"{split_name} 数据已保存到: {split_dir}")
    
    # 保存统计信息
    stats = {
        "train": {
            "molecules": len(train_data['simplified_graphs']),
            "simplified_graphs": len(train_data['simplified_graphs']),
            "explicit_h_graphs": len(train_data['explicit_h_graphs']),
            "smiles_1": len(train_data['smiles_1']),
            "smiles_2": len(train_data['smiles_2']),
            "smiles_3": len(train_data['smiles_3']),
            "smiles_4": len(train_data['smiles_4'])
        },
        "val": {
            "molecules": len(val_data['simplified_graphs']),
            "simplified_graphs": len(val_data['simplified_graphs']),
            "explicit_h_graphs": len(val_data['explicit_h_graphs']),
            "smiles_1": len(val_data['smiles_1']),
            "smiles_2": len(val_data['smiles_2']),
            "smiles_3": len(val_data['smiles_3']),
            "smiles_4": len(val_data['smiles_4'])
        },
        "test": {
            "molecules": len(test_data['simplified_graphs']),
            "simplified_graphs": len(test_data['simplified_graphs']),
            "explicit_h_graphs": len(test_data['explicit_h_graphs']),
            "smiles_1": len(test_data['smiles_1']),
            "smiles_2": len(test_data['smiles_2']),
            "smiles_3": len(test_data['smiles_3']),
            "smiles_4": len(test_data['smiles_4'])
        }
    }
    
    stats_path = os.path.join(output_dir, "conversion_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"统计信息已保存到: {stats_path}")
    
    total_molecules = (len(train_data['simplified_graphs']) + 
                      len(val_data['simplified_graphs']) + 
                      len(test_data['simplified_graphs']))
    print(f"\n转换完成！共处理了 {total_molecules} 个分子。")
    print(f"所有文件已保存到目录: {output_dir}")

def test_conversion():
    """测试转换功能"""
    print("=== 测试转换功能 ===")
    
    # 加载少量数据进行测试
    dataset = LoadData('ZINC')
    trainset = dataset.train
    
    # 测试前3个分子
    for i in range(3):
        dgl_graph, label = trainset[i]
        print(f"\n--- 测试分子 {i} ---")
        
        # 转换为RDKit分子
        mol = dgl_graph_to_mol(dgl_graph)
        if mol is None:
            print("转换失败")
            continue
        
        # 生成简化图
        simplified_g = mol_to_simplified_graph(mol)
        print(f"简化图: {simplified_g.num_nodes()} 节点, {simplified_g.num_edges()} 边")
        print(f"节点特征范围: {simplified_g.ndata['feat'].min().item()} - {simplified_g.ndata['feat'].max().item()}")
        
        # 生成显式氢原子图
        explicit_h_g = mol_to_explicit_h_graph(mol)
        print(f"显式氢原子图: {explicit_h_g.num_nodes()} 节点, {explicit_h_g.num_edges()} 边")
        print(f"节点特征范围: {explicit_h_g.ndata['feat'].min().item()} - {explicit_h_g.ndata['feat'].max().item()}")
        
        # 生成四种不同的SMILES并打印
        smiles_dict = generate_four_smiles_formats(mol)
        
        print(f"SMILES 1 (直接): {smiles_dict['smiles_1']}")
        print(f"SMILES 2 (显式H): {smiles_dict['smiles_2']}")
        print(f"SMILES 3 (AddHs): {smiles_dict['smiles_3']}")
        print(f"SMILES 4 (AddHs+显式H): {smiles_dict['smiles_4']}")

if __name__ == '__main__':
    # 先运行测试
    test_conversion()
    
    # 询问是否继续处理完整数据集
    response = input("\n是否继续处理完整的ZINC数据集（保持划分）？(y/n): ")
    if response.lower() == 'y':
        process_zinc_dataset_with_splits()
    else:
        print("已取消处理完整数据集。") 