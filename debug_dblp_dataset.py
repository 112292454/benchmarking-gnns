#!/usr/bin/env python3
"""
调试DBLP数据集的性能问题
分析数据集内容、特征和标签分布
"""

import os
import json
import pickle
import numpy as np
import torch
from collections import Counter

# 添加当前目录到路径
import sys
sys.path.append('.')

from data.gnn_dblp_use import DBLPGnnDataset
from data.tu_official_mem import DBLPv1OfficialDataset

def analyze_dataset_structure(dataset, name):
    """分析数据集的基本结构"""
    print(f"\n=== {name} 数据集分析 ===")
    
    # 基本统计
    train_size = len(dataset.train)
    val_size = len(dataset.val)
    test_size = len(dataset.test)
    total_size = train_size + val_size + test_size
    
    print(f"数据集大小: Train={train_size}, Val={val_size}, Test={test_size}, Total={total_size}")
    
    # 分析标签分布
    train_labels = [dataset.train[i][1] for i in range(train_size)]
    val_labels = [dataset.val[i][1] for i in range(val_size)]
    test_labels = [dataset.test[i][1] for i in range(test_size)]
    
    all_labels = train_labels + val_labels + test_labels
    label_counter = Counter(all_labels)
    unique_classes = len(label_counter)
    
    print(f"类别数量: {unique_classes}")
    print(f"标签分布: {dict(label_counter)}")
    
    # 检查数据平衡性
    if len(label_counter) > 1:
        min_count = min(label_counter.values())
        max_count = max(label_counter.values())
        imbalance_ratio = max_count / min_count
        print(f"类别不平衡比例: {imbalance_ratio:.2f} (最大类/最小类)")
        
        # 随机猜测准确率
        total_samples = len(all_labels)
        random_acc = max(label_counter.values()) / total_samples
        print(f"随机猜测准确率: {random_acc:.4f} ({random_acc*100:.2f}%)")
    
    # 分析全部图结构 - 完整统计
    print("正在分析全部图的结构特征...")
    
    all_graphs = []
    all_labels = []
    
    # 收集所有图数据 (训练+验证+测试)
    for i in range(train_size):
        graph, label = dataset.train[i]
        all_graphs.append(graph)
        all_labels.append(label)
        
    for i in range(val_size):
        graph, label = dataset.val[i]
        all_graphs.append(graph)
        all_labels.append(label)
        
    for i in range(test_size):
        graph, label = dataset.test[i]
        all_graphs.append(graph)
        all_labels.append(label)
    
    if all_graphs:
        # 图结构统计
        num_nodes = [g.number_of_nodes() for g in all_graphs]
        num_edges = [g.number_of_edges() for g in all_graphs]
        
        print(f"节点数量统计 (全部{len(all_graphs)}个图): min={min(num_nodes)}, max={max(num_nodes)}, avg={np.mean(num_nodes):.1f}, std={np.std(num_nodes):.1f}")
        print(f"边数量统计 (全部{len(all_graphs)}个图): min={min(num_edges)}, max={max(num_edges)}, avg={np.mean(num_edges):.1f}, std={np.std(num_edges):.1f}")
        
        # 特征维度检查
        first_graph = all_graphs[0]
        node_feat_dim = first_graph.ndata['feat'].shape[1] if len(first_graph.ndata['feat'].shape) > 1 else 1
        edge_feat_dim = first_graph.edata['feat'].shape[1] if len(first_graph.edata['feat'].shape) > 1 else 1
        print(f"节点特征维度: {node_feat_dim}")
        print(f"边特征维度: {edge_feat_dim}")
        
        # 收集所有节点特征和边特征进行全局统计
        print("正在收集全部节点和边特征...")
        all_node_features = []
        all_edge_features = []
        
        for graph in all_graphs:
            node_feat = graph.ndata['feat'].float().view(-1)  # 展平节点特征
            edge_feat = graph.edata['feat'].float().view(-1)  # 展平边特征
            all_node_features.append(node_feat)
            all_edge_features.append(edge_feat)
        
        # 合并所有特征
        all_node_feat_tensor = torch.cat(all_node_features, dim=0)
        all_edge_feat_tensor = torch.cat(all_edge_features, dim=0)
        
        # 节点特征全局统计
        node_feat_stats = {
            'total_nodes': len(all_node_feat_tensor),
            'mean': torch.mean(all_node_feat_tensor).item(),
            'std': torch.std(all_node_feat_tensor).item(),
            'min': torch.min(all_node_feat_tensor).item(),
            'max': torch.max(all_node_feat_tensor).item(),
            'unique_values': len(torch.unique(all_node_feat_tensor)),
            'dtype': str(first_graph.ndata['feat'].dtype)
        }
        print(f"节点特征全局统计: {node_feat_stats}")
        
        # 边特征全局统计
        edge_feat_stats = {
            'total_edges': len(all_edge_feat_tensor),
            'mean': torch.mean(all_edge_feat_tensor).item(),
            'std': torch.std(all_edge_feat_tensor).item(),
            'min': torch.min(all_edge_feat_tensor).item(),
            'max': torch.max(all_edge_feat_tensor).item(),
            'unique_values': len(torch.unique(all_edge_feat_tensor)),
            'dtype': str(first_graph.edata['feat'].dtype)
        }
        print(f"边特征全局统计: {edge_feat_stats}")
        
        # 检查特征是否有信息量
        node_info_content = node_feat_stats['std'] / (node_feat_stats['max'] - node_feat_stats['min'] + 1e-8)
        edge_info_content = edge_feat_stats['std'] / (edge_feat_stats['max'] - edge_feat_stats['min'] + 1e-8) if edge_feat_stats['max'] > edge_feat_stats['min'] else 0
        
        print(f"节点特征信息含量 (std/range): {node_info_content:.4f}")
        print(f"边特征信息含量 (std/range): {edge_info_content:.4f}")
        
        # 检查特征值分布
        node_unique_ratio = node_feat_stats['unique_values'] / node_feat_stats['total_nodes']
        edge_unique_ratio = edge_feat_stats['unique_values'] / edge_feat_stats['total_edges']
        
        print(f"节点特征唯一值比例: {node_unique_ratio:.4f} ({node_feat_stats['unique_values']}/{node_feat_stats['total_nodes']})")
        print(f"边特征唯一值比例: {edge_unique_ratio:.4f} ({edge_feat_stats['unique_values']}/{edge_feat_stats['total_edges']})")
        
        # 显示一些特征值样本
        node_unique_values = torch.unique(all_node_feat_tensor)[:20]  # 前20个唯一值
        edge_unique_values = torch.unique(all_edge_feat_tensor)[:20]  # 前20个唯一值
        
        print(f"节点特征唯一值样本 (前20个): {node_unique_values.tolist()}")
        print(f"边特征唯一值样本 (前20个): {edge_unique_values.tolist()}")

def analyze_raw_data():
    """分析原始数据文件内容"""
    print("\n=== 原始数据分析 ===")
    
    data_dir = '/home/gzy/py/benchmarking-gnns/new_data/gnn_use/dblp'
    
    # 读取原始数据
    with open(os.path.join(data_dir, 'data.pkl'), 'rb') as f:
        payload = pickle.load(f)
    
    with open(os.path.join(data_dir, 'train_index.json'), 'r') as f:
        train_idx = json.load(f)
    
    with open(os.path.join(data_dir, 'val_index.json'), 'r') as f:
        val_idx = json.load(f)
        
    with open(os.path.join(data_dir, 'test_index.json'), 'r') as f:
        test_idx = json.load(f)
    
    print(f"原始数据总数: {len(payload)}")
    print(f"训练索引数: {len(train_idx)}")
    print(f"验证索引数: {len(val_idx)}")
    print(f"测试索引数: {len(test_idx)}")
    
    # 检查索引是否有重叠
    train_set = set(train_idx)
    val_set = set(val_idx) 
    test_set = set(test_idx)
    
    print(f"训练/验证重叠: {len(train_set & val_set)}")
    print(f"训练/测试重叠: {len(train_set & test_set)}")
    print(f"验证/测试重叠: {len(val_set & test_set)}")
    
    # 分析原始数据中的标签分布
    raw_labels = [y for g, y in payload]
    raw_label_counter = Counter(raw_labels)
    print(f"原始数据标签分布: {dict(raw_label_counter)}")

def quick_train_test():
    """快速训练测试，验证数据集是否可训练"""
    print("\n=== 快速训练测试 ===")
    
    from data.data import LoadData
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    
    # 加载自定义数据集
    dataset = LoadData('DBLP_v1')
    
    # 简单的MLP分类器
    class SimpleMLP(nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, out_dim)
            )
        
        def forward(self, g, feat):
            # 简单的全局平均池化
            batch_num_nodes = g.batch_num_nodes()
            pooled = []
            start_idx = 0
            for num_nodes in batch_num_nodes:
                end_idx = start_idx + num_nodes
                node_feat = feat[start_idx:end_idx]
                pooled_feat = torch.mean(node_feat, dim=0)
                pooled.append(pooled_feat)
                start_idx = end_idx
            return self.layers(torch.stack(pooled))
    
    # 获取特征维度
    sample_graph, sample_label = dataset.train[0]
    in_dim = sample_graph.ndata['feat'].shape[1]
    
    # 获取类别数
    all_labels = []
    for i in range(len(dataset.train)):
        all_labels.append(dataset.train[i][1])
    num_classes = len(set(all_labels))
    
    print(f"输入特征维度: {in_dim}")
    print(f"输出类别数: {num_classes}")
    
    # 创建模型
    model = SimpleMLP(in_dim, 64, num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    # 创建数据加载器
    train_loader = DataLoader(dataset.train, batch_size=32, shuffle=True, collate_fn=dataset.collate)
    
    # 训练几个epoch
    model.train()
    for epoch in range(5):
        epoch_loss = 0
        correct = 0
        total = 0
        
        for batch_graphs, batch_labels in train_loader:
            optimizer.zero_grad()
            
            batch_feat = batch_graphs.ndata['feat']
            outputs = model(batch_graphs, batch_feat)
            loss = criterion(outputs, batch_labels)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
        
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}: Loss = {epoch_loss/len(train_loader):.4f}, Accuracy = {accuracy:.2f}%")

def main():
    print("开始分析DBLP数据集问题...")
    
    try:
        # 分析原始数据
        analyze_raw_data()
        
        # 分析自定义数据集
        custom_dataset = DBLPGnnDataset('DBLP_v1')
        analyze_dataset_structure(custom_dataset, "自定义DBLP")
        
        # 分析官方数据集
        official_dataset = DBLPv1OfficialDataset('DBLP_v1')
        analyze_dataset_structure(official_dataset, "官方DBLP_v1")
        
        # 快速训练测试
        quick_train_test()
        
    except Exception as e:
        print(f"分析过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
