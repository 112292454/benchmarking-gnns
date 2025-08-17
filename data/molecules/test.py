import torch
import dgl
import re
import pickle
import os
import sys
from rdkit import Chem
from rdkit.Chem.Draw import MolToImage
from rdkit.Chem import Descriptors
import matplotlib.pyplot as plt

# 添加项目根目录到Python路径
project_root = '/home/gzy/py/benchmarking-gnns'
sys.path.insert(0, project_root)

from data.data import LoadData

# --- 1. 定义 ZINC 数据集的特征映射关系 (保持不变) ---
ATOM_MAP = {
    'C': 0, 'O': 1, 'N': 2, 'F': 3, 'C H1': 4, 'S': 5, 'Cl': 6, 'O -': 7,
    'N H1 +': 8, 'Br': 9, 'N H3 +': 10, 'N H2 +': 11, 'N +': 12, 'N -': 13,
    'S -': 14, 'I': 15, 'P': 16, 'O H1 +': 17, 'N H1 -': 18, 'O +': 19,
    'S +': 20, 'P H1': 21, 'P H2': 22, 'C H2 -': 23, 'P +': 24,
    'S H1 +': 25, 'C H1 -': 26, 'P H1 +': 27
}
BOND_MAP = {'NONE': 0, 'SINGLE': 1, 'DOUBLE': 2, 'TRIPLE': 3}

# --- 2. 创建反向映射和 RDKit 特定映射 (保持不变) ---
ATOM_MAP_REV = {v: k for k, v in ATOM_MAP.items()}
BOND_MAP_REV = {v: k for k, v in BOND_MAP.items()}
RDKIT_BOND_MAP = {
    'SINGLE': Chem.BondType.SINGLE,
    'DOUBLE': Chem.BondType.DOUBLE,
    'TRIPLE': Chem.BondType.TRIPLE,
}

# --- 3. 辅助函数 (保持不变) ---
def parse_atom_feature(feature_str):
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

# --- 4. 核心转换函数 (重构为返回 Mol 对象) ---
def dgl_graph_to_mol(g: dgl.DGLGraph):
    """
    核心转换函数：将 DGL 图对象转换为 RDKit 的 Mol 对象。
    
    Args:
        g (dgl.DGLGraph): 来自 ZINC 数据集的 DGL 图对象。
    
    Returns:
        rdkit.Chem.Mol: RDKit 分子对象，如果转换失败则返回 None。
    """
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


# --- 6. 新增：可视化分子的函数 ---
def visualize_molecule(mol, title="", save_path=None):
    """使用 Matplotlib 显示 RDKit 分子对象的图像。"""
    img = MolToImage(mol, size=(300, 300))
    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"分子图像已保存到: {save_path}")
    else:
        plt.show()
    plt.close()

def visualize_dgl_graph(g, title="", save_path=None):
    """可视化DGL图结构 - 显示原子类型和化学键类型"""
    plt.figure(figsize=(10, 8))
    
    # 获取图的节点和边信息
    num_nodes = g.num_nodes()
    num_edges = g.num_edges()
    
    # 获取节点特征（原子类型）
    node_features = g.ndata['feat']
    
    # 获取边特征（化学键类型）
    edge_features = g.edata['feat']
    u, v = g.edges()
    
    # 创建更好的节点布局（使用spring布局的简化版本）
    import numpy as np
    from scipy.spatial.distance import pdist, squareform
    
    # 创建邻接矩阵
    adj_matrix = np.zeros((num_nodes, num_nodes))
    for i in range(g.num_edges()):
        src, dst = u[i].item(), v[i].item()
        adj_matrix[src, dst] = 1
        adj_matrix[dst, src] = 1
    
    # 使用简单的力导向布局
    pos = np.random.rand(num_nodes, 2) * 2 - 1  # 随机初始位置
    
    # 简单的力导向迭代
    for _ in range(50):
        new_pos = pos.copy()
        for i in range(num_nodes):
            force = np.zeros(2)
            for j in range(num_nodes):
                if i != j:
                    diff = pos[j] - pos[i]
                    dist = np.linalg.norm(diff)
                    if dist > 0:
                        if adj_matrix[i, j] > 0:  # 连接的节点相互吸引
                            force += diff * 0.1 / dist
                        else:  # 未连接的节点相互排斥
                            force -= diff * 0.05 / (dist**2)
            new_pos[i] += force * 0.1
        pos = new_pos
    
    # 绘制边（化学键）
    bond_colors = {1: 'black', 2: 'red', 3: 'blue'}  # 单键、双键、三键
    bond_widths = {1: 1, 2: 2, 3: 3}
    
    for i in range(g.num_edges()):
        src, dst = u[i].item(), v[i].item()
        bond_type = edge_features[i].item()
        color = bond_colors.get(bond_type, 'gray')
        width = bond_widths.get(bond_type, 1)
        plt.plot([pos[src, 0], pos[dst, 0]], [pos[src, 1], pos[dst, 1]], 
                color=color, linewidth=width, alpha=0.7)
    
    # 绘制节点（原子）
    atom_colors = {
        0: 'lightgray',   # C
        1: 'red',         # O  
        2: 'blue',        # N
        3: 'green',       # F
        5: 'yellow',      # S
        6: 'orange',      # Cl
        9: 'darkred',     # Br
        15: 'purple',     # I
        16: 'brown'       # P
    }
    
    for i in range(num_nodes):
        atom_type = node_features[i].item()
        color = atom_colors.get(atom_type, 'lightblue')
        
        # 获取原子符号
        atom_str = ATOM_MAP_REV.get(atom_type, f'Atom{atom_type}')
        symbol = atom_str.split()[0]  # 取第一个部分作为原子符号
        
        plt.scatter(pos[i, 0], pos[i, 1], c=color, s=200, zorder=3, edgecolors='black', linewidth=1)
        plt.annotate(symbol, (pos[i, 0], pos[i, 1]), xytext=(0, 0), 
                    textcoords='offset points', ha='center', va='center', 
                    fontsize=10, fontweight='bold')
    
    plt.title(f"{title}\nNodes: {num_nodes}, Edges: {num_edges}")
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    # 添加图例
    legend_elements = [
        plt.Line2D([0], [0], color='black', linewidth=1, label='Single Bond'),
        plt.Line2D([0], [0], color='red', linewidth=2, label='Double Bond'),
        plt.Line2D([0], [0], color='blue', linewidth=3, label='Triple Bond')
    ]
    plt.legend(handles=legend_elements, loc='upper right')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"DGL图结构已保存到: {save_path}")
    else:
        plt.show()
    plt.close()


def compare_graph_structures(dgl_graph, rdkit_mol, molecule_index):
    """详细比较DGL图和RDKit分子的结构"""
    print(f"\n=== 分子 {molecule_index} 结构对比分析 ===")
    
    # DGL图信息
    dgl_nodes = dgl_graph.num_nodes()
    dgl_edges = dgl_graph.num_edges()
    dgl_node_features = dgl_graph.ndata['feat']
    dgl_edge_features = dgl_graph.edata['feat']
    
    # RDKit分子信息
    rdkit_atoms = rdkit_mol.GetNumAtoms()
    rdkit_bonds = rdkit_mol.GetNumBonds()
    
    print(f"DGL图结构:")
    print(f"  - 节点数: {dgl_nodes}")
    print(f"  - 边数: {dgl_edges}")
    
    # 检查DGL图是否为双向图
    u, v = dgl_graph.edges()
    unique_edges = set()
    for i in range(dgl_graph.num_edges()):
        src, dst = u[i].item(), v[i].item()
        # 将边标准化为有序对（较小的节点在前）
        edge = tuple(sorted([src, dst]))
        unique_edges.add(edge)
    dgl_unique_edges = len(unique_edges)
    
    print(f"  - 唯一边数（去重后）: {dgl_unique_edges}")
    print(f"  - 是否为双向图: {'是' if dgl_edges == 2 * dgl_unique_edges else '否'}")
    
    print(f"  - 原子类型分布:")
    atom_counts = {}
    for feat in dgl_node_features:
        atom_type = ATOM_MAP_REV.get(feat.item(), f'Unknown_{feat.item()}')
        atom_counts[atom_type] = atom_counts.get(atom_type, 0) + 1
    for atom_type, count in atom_counts.items():
        print(f"    {atom_type}: {count}")
    
    print(f"  - 化学键类型分布:")
    bond_counts = {}
    for feat in dgl_edge_features:
        bond_type = BOND_MAP_REV.get(feat.item(), f'Unknown_{feat.item()}')
        bond_counts[bond_type] = bond_counts.get(bond_type, 0) + 1
    for bond_type, count in bond_counts.items():
        print(f"    {bond_type}: {count}")
    
    print(f"\nRDKit分子结构:")
    print(f"  - 原子数: {rdkit_atoms}")
    print(f"  - 化学键数: {rdkit_bonds}")
    print(f"  - 原子类型分布:")
    rdkit_atom_counts = {}
    for atom in rdkit_mol.GetAtoms():
        symbol = atom.GetSymbol()
        rdkit_atom_counts[symbol] = rdkit_atom_counts.get(symbol, 0) + 1
    for symbol, count in rdkit_atom_counts.items():
        print(f"    {symbol}: {count}")
    
    print(f"  - 化学键类型分布:")
    rdkit_bond_counts = {}
    for bond in rdkit_mol.GetBonds():
        bond_type = str(bond.GetBondType())
        rdkit_bond_counts[bond_type] = rdkit_bond_counts.get(bond_type, 0) + 1
    for bond_type, count in rdkit_bond_counts.items():
        print(f"    {bond_type}: {count}")
    
    # 结构一致性检查
    print(f"\n结构一致性检查:")
    if dgl_nodes == rdkit_atoms:
        print(f"  ✓ 原子数量一致: {dgl_nodes}")
    else:
        print(f"  ✗ 原子数量不一致: DGL={dgl_nodes}, RDKit={rdkit_atoms}")
    
    # 比较去重后的边数与RDKit化学键数
    if dgl_unique_edges == rdkit_bonds:
        print(f"  ✓ 化学键数量一致（考虑双向边）: DGL去重后={dgl_unique_edges}, RDKit={rdkit_bonds}")
    else:
        print(f"  ✗ 化学键数量不一致: DGL去重后={dgl_unique_edges}, RDKit={rdkit_bonds}")
    
    # 检查是否有结构变化
    structure_changed = (dgl_nodes != rdkit_atoms) or (dgl_unique_edges != rdkit_bonds)
    if structure_changed:
        print(f"  ⚠️  检测到结构变化！转换过程中分子结构发生了改变。")
    else:
        print(f"  ✓ 结构完全一致，转换过程中没有结构变化。")


# --- 7. 主程序：加载真实数据并测试 ---
if __name__ == '__main__':
    # 创建输出目录
    output_dir = "molecule_visualizations"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    DATASET_NAME = 'ZINC'
    dataset = LoadData(DATASET_NAME)
    trainset, valset, testset = dataset.train, dataset.val, dataset.test
    
    if trainset:
        # 测试前10个分子以更好地验证双向边假设
        num_molecules_to_test = 10
        print(f"\n--- 将在 ZINC 训练集的前 {num_molecules_to_test} 个分子上进行测试 ---\n")
        
        for i in range(num_molecules_to_test):
            # 每个元素是一个元组 (graph, label)
            dgl_graph, label = trainset[i]
            
            print(f"=============== 处理分子索引: {i} ================")
            print("原始 DGL 图结构:")
            print(dgl_graph)
            
            # 保存DGL图结构可视化
            dgl_save_path = os.path.join(output_dir, f"molecule_{i}_dgl_graph.png")
            visualize_dgl_graph(dgl_graph, title=f"原始DGL图 - 分子 {i}", save_path=dgl_save_path)
            
            # 核心转换步骤
            rdkit_mol = dgl_graph_to_mol(dgl_graph)
            
            if rdkit_mol:
                # 检查结构：通过生成SMILES并可视化来进行验证
                # 这一步确认了我们的代码正确地解读了DGL图的节点和边
                smiles = Chem.MolToSmiles(rdkit_mol,allHsExplicit=True)
                print(f"\n[检查成功] DGL 图已转换为 RDKit Mol 对象。")
                print(f"生成的 SMILES: {smiles}")
                
                # 保存RDKit分子可视化
                mol_save_path = os.path.join(output_dir, f"molecule_{i}_rdkit_mol.png")
                visualize_molecule(rdkit_mol, title=f"RDKit分子 {i}\nSMILES: {smiles}", save_path=mol_save_path)
                
                # 进行结构对比分析
                compare_graph_structures(dgl_graph, rdkit_mol, i)
                
                # 打印详细信息
                print(f"分子 {i} 详细信息:")
                print(f"  - 原子数: {rdkit_mol.GetNumAtoms()}")
                print(f"  - 化学键数: {rdkit_mol.GetNumBonds()}")
                print(f"  - 分子量: {Descriptors.ExactMolWt(rdkit_mol):.2f}")
                print(f"  - DGL图文件: {dgl_save_path}")
                print(f"  - RDKit分子文件: {mol_save_path}")
            else:
                print("\n[检查失败] 未能将此 DGL 图转换为有效的分子。")
            
            print("=" * 55 + "\n")
        
        print(f"\n所有可视化图像已保存到目录: {output_dir}")
        print("您可以在VSCode中查看这些PNG文件。")