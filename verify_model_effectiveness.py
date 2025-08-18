#!/usr/bin/env python3
"""
验证GNN模型在其他TU数据集上的有效性
确认DBLP性能问题是否由数据集本身造成
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from dgl.data import TUDataset
import dgl

sys.path.append('.')
from nets.superpixels_graph_classification.load_net import gnn_model

class DotDict(dict):
    def __init__(self, **kwds):
        self.update(kwds)
        self.__dict__ = self

def prepare_tu_dataset(dataset_name):
    """准备TU数据集"""
    print(f"加载 {dataset_name} 数据集...")
    
    ds = TUDataset(dataset_name)
    graphs = [g for g, y in ds]
    labels = [int(y) for g, y in ds]
    
    print(f"原始数据大小: {len(graphs)}")
    print(f"类别数: {len(set(labels))}")
    
    # 统一特征处理
    for i, g in enumerate(graphs):
        # 节点特征
        if 'feat' not in g.ndata:
            if 'node_labels' in g.ndata:
                node_feat = g.ndata['node_labels'].float()
                if node_feat.dim() == 1:
                    node_feat = node_feat.unsqueeze(1)
            else:
                # 使用度特征
                node_feat = g.in_degrees().float().unsqueeze(1)
            g.ndata['feat'] = node_feat
        else:
            g.ndata['feat'] = g.ndata['feat'].float()
            
        # 边特征
        if 'feat' not in g.edata:
            g.edata['feat'] = torch.zeros(g.number_of_edges(), 1).float()
        else:
            g.edata['feat'] = g.edata['feat'].float()
            
        graphs[i] = g
    
    # 简单的80/10/10划分
    n_graphs = len(graphs)
    train_size = int(0.8 * n_graphs)
    val_size = int(0.1 * n_graphs)
    
    indices = np.random.permutation(n_graphs)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    train_graphs = [graphs[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    val_graphs = [graphs[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    test_graphs = [graphs[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]
    
    print(f"训练集: {len(train_graphs)}, 验证集: {len(val_graphs)}, 测试集: {len(test_graphs)}")
    
    return (train_graphs, train_labels), (val_graphs, val_labels), (test_graphs, test_labels)

def collate_fn(samples):
    """数据整理函数"""
    graphs, labels = map(list, zip(*samples))
    batched = dgl.batch(graphs)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    return batched, labels_tensor

def evaluate_model_on_dataset(dataset_name, model_name='GCN', epochs=50):
    """在指定数据集上评估模型"""
    print(f"\\n{'='*60}")
    print(f"测试 {model_name} 在 {dataset_name} 数据集上的性能")
    print(f"{'='*60}")
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 准备数据
    (train_graphs, train_labels), (val_graphs, val_labels), (test_graphs, test_labels) = prepare_tu_dataset(dataset_name)
    
    # 获取数据集特征
    sample_graph = train_graphs[0]
    in_dim = sample_graph.ndata['feat'].shape[1]
    in_dim_edge = sample_graph.edata['feat'].shape[1]
    num_classes = len(set(train_labels))
    
    # 计算图统计
    num_nodes = [g.number_of_nodes() for g in train_graphs + val_graphs + test_graphs]
    num_edges = [g.number_of_edges() for g in train_graphs + val_graphs + test_graphs]
    
    print(f"数据集统计:")
    print(f"  节点特征维度: {in_dim}")
    print(f"  边特征维度: {in_dim_edge}")
    print(f"  类别数: {num_classes}")
    print(f"  平均节点数: {np.mean(num_nodes):.1f} (std: {np.std(num_nodes):.1f})")
    print(f"  平均边数: {np.mean(num_edges):.1f} (std: {np.std(num_edges):.1f})")
    
    # 创建数据加载器
    train_data = list(zip(train_graphs, train_labels))
    val_data = list(zip(val_graphs, val_labels))
    test_data = list(zip(test_graphs, test_labels))
    
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False, collate_fn=collate_fn)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 配置模型参数
    net_params = DotDict(
        device=device,
        in_dim=in_dim,
        in_dim_edge=in_dim_edge,
        n_classes=num_classes,
        L=4,
        hidden_dim=64,
        out_dim=64,
        residual=True,
        readout='mean',
        in_feat_dropout=0.0,
        dropout=0.1,
        batch_norm=True,
        self_loop=False,
        edge_feat=True
    )
    
    # 创建模型
    model = gnn_model(model_name, net_params)
    model = model.to(device)
    
    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    # 训练循环
    best_val_acc = 0
    best_test_acc = 0
    
    for epoch in range(epochs):
        # 训练
        model.train()
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0
        
        for batch_graphs, batch_labels in train_loader:
            batch_graphs = batch_graphs.to(device)
            batch_x = batch_graphs.ndata['feat'].to(device)
            batch_e = batch_graphs.edata['feat'].to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_graphs, batch_x, batch_e)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            epoch_total += batch_labels.size(0)
            epoch_correct += (predicted == batch_labels).sum().item()
        
        train_acc = epoch_correct / epoch_total
        
        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_graphs, batch_labels in val_loader:
                batch_graphs = batch_graphs.to(device)
                batch_x = batch_graphs.ndata['feat'].to(device)
                batch_e = batch_graphs.edata['feat'].to(device)
                batch_labels = batch_labels.to(device)
                
                outputs = model(batch_graphs, batch_x, batch_e)
                _, predicted = torch.max(outputs, 1)
                val_total += batch_labels.size(0)
                val_correct += (predicted == batch_labels).sum().item()
        
        val_acc = val_correct / val_total
        
        # 测试（每10个epoch一次）
        if epoch % 10 == 0 or epoch == epochs - 1:
            model.eval()
            test_correct = 0
            test_total = 0
            
            with torch.no_grad():
                for batch_graphs, batch_labels in test_loader:
                    batch_graphs = batch_graphs.to(device)
                    batch_x = batch_graphs.ndata['feat'].to(device)
                    batch_e = batch_graphs.edata['feat'].to(device)
                    batch_labels = batch_labels.to(device)
                    
                    outputs = model(batch_graphs, batch_x, batch_e)
                    _, predicted = torch.max(outputs, 1)
                    test_total += batch_labels.size(0)
                    test_correct += (predicted == batch_labels).sum().item()
            
            test_acc = test_correct / test_total
            if test_acc > best_test_acc:
                best_test_acc = test_acc
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                
            print(f"Epoch {epoch:2d}: Train Acc={train_acc:.4f} | Val Acc={val_acc:.4f} | Test Acc={test_acc:.4f}")
        else:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
    
    print(f"\\n{dataset_name} 最终结果:")
    print(f"  最佳验证准确率: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"  最佳测试准确率: {best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
    
    # 随机猜测基线
    label_counts = np.bincount(train_labels)
    random_acc = max(label_counts) / len(train_labels)
    improvement = (best_test_acc - random_acc) / random_acc * 100 if random_acc > 0 else 0
    
    print(f"  随机猜测基线: {random_acc:.4f} ({random_acc*100:.2f}%)")
    print(f"  相对改进: {improvement:.2f}%")
    
    return best_test_acc, best_val_acc, random_acc

def main():
    """主函数"""
    print("验证GNN模型在不同TU数据集上的有效性")
    print("="*60)
    
    # 测试的数据集列表（选择一些经典且相对简单的）
    test_datasets = [
        'MUTAG',      # 188个图，2分类，经典数据集
        'PROTEINS',   # 1113个图，2分类
        'ENZYMES',    # 600个图，6分类
        'DD',         # 1178个图，2分类
        'DBLP_v1'     # 对比我们的问题数据集
    ]
    
    results = []
    
    for dataset_name in test_datasets:
        try:
            test_acc, val_acc, random_acc = evaluate_model_on_dataset(dataset_name)
            results.append((dataset_name, test_acc, val_acc, random_acc))
        except Exception as e:
            print(f"测试 {dataset_name} 时出错: {e}")
            results.append((dataset_name, 0, 0, 0))
    
    # 汇总结果
    print(f"\\n{'='*80}")
    print("所有数据集结果汇总:")
    print(f"{'='*80}")
    print(f"{'数据集':<15} {'测试准确率':<12} {'验证准确率':<12} {'随机基线':<12} {'相对改进':<12}")
    print("-" * 80)
    
    for dataset_name, test_acc, val_acc, random_acc in results:
        if test_acc > 0:
            improvement = (test_acc - random_acc) / random_acc * 100 if random_acc > 0 else 0
            print(f"{dataset_name:<15} {test_acc:<12.4f} {val_acc:<12.4f} {random_acc:<12.4f} {improvement:<12.2f}%")
        else:
            print(f"{dataset_name:<15} {'ERROR':<12} {'ERROR':<12} {'ERROR':<12} {'ERROR':<12}")

if __name__ == "__main__":
    main()
